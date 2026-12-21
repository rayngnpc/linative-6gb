#pragma once

// Pure PipelineDesc decoder & Vulkan 1.4 state mapper (no Vulkan runtime objects, no device, no threads):
// - Graphics pipeline subobject stream (Device slot 86, 0x2b0-byte 15-subobject stream from 0x14086f090)
// - Compute pipeline description (Device slot 62 at 0x14247fe66 and XboxBvhBuilder.dll+0xc4e1)
//
// Maps every fixed-function state (blend, rasterizer, depth-stencil1, multisample, input layout,
// primitive topology including console rect-list 0x13, render target formats, DSV format) to
// Vulkan 1.4 struct values as pure data with maximum dynamic state.
// Stops loudly on unknown subobject types, truncated streams, or unknown enum/format values.

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gfx/desc/root_signature.h"
#include "gfx/gfx_abi.h"

namespace host::gfx {

// Scarlett D3D12_PIPELINE_STATE_SUBOBJECT_TYPE (d3d12_xs.h:14196).
enum D3D12PipelineStateSubobjectType : uint32_t {
    kPsoSubobjectRootSignature = 0,
    kPsoSubobjectVs = 1,
    kPsoSubobjectPs = 2,
    kPsoSubobjectDs = 3,
    kPsoSubobjectHs = 4,
    kPsoSubobjectGs = 5,
    kPsoSubobjectCs = 6,
    kPsoSubobjectStreamOutput = 7,
    kPsoSubobjectBlend = 8,
    kPsoSubobjectSampleMask = 9,
    kPsoSubobjectRasterizer = 10,
    kPsoSubobjectDepthStencil = 11,
    kPsoSubobjectInputLayout = 12,
    kPsoSubobjectIbStripCutValue = 13,
    kPsoSubobjectPrimitiveTopology = 14,
    kPsoSubobjectRenderTargetFormats = 15,
    kPsoSubobjectDepthStencilFormat = 16,
    kPsoSubobjectSampleDesc = 17,
    kPsoSubobjectNodeMask = 18,
    kPsoSubobjectCachedPso = 19,
    kPsoSubobjectFlags = 20,
    kPsoSubobjectDepthStencil1 = 21,
    kPsoSubobjectViewInstancing = 22,
    kPsoSubobjectAs = 23,
    kPsoSubobjectMs = 24,
    // Xbox-specific stream subobjects
    kPsoSubobjectXboxPixelShaderOptions = 25,
    kPsoSubobjectXboxDepthStencilOptions = 26,
    kPsoSubobjectXboxGraphicsShaderLimits = 27,
    kPsoSubobjectXboxTessellationParameters = 28,
    kPsoSubobjectXboxComputeShaderLimits = 29,
    // Newer D3D12 subobjects appended after the released Xbox stream ABI
    kPsoSubobjectDepthStencil2 = 100,
    kPsoSubobjectRasterizer1 = 101,
    kPsoSubobjectRasterizer2 = 102,
    kPsoSubobjectMaxValid = 103,
};

// D3D12_INDEX_BUFFER_STRIP_CUT_VALUE (d3d12_xs.h:13685).
enum D3D12IndexBufferStripCutValue : uint32_t {
    kIbStripCutDisabled = 0,
    kIbStripCut0xFFFF = 1,
    kIbStripCut0xFFFFFFFF = 2,
};

// D3D12_STREAM_OUTPUT_DESC (d3d12_xs.h:13670).
struct D3D12StreamOutputDesc {
    const void* so_declaration; // const D3D12_SO_DECLARATION_ENTRY*
    uint32_t num_entries;
    uint32_t pad0;
    const uint32_t* buffer_strides;
    uint32_t num_strides;
    uint32_t rasterized_stream;
};
static_assert(sizeof(D3D12StreamOutputDesc) == 32);
static_assert(alignof(D3D12StreamOutputDesc) == 8);
static_assert(offsetof(D3D12StreamOutputDesc, num_entries) == 8);
static_assert(offsetof(D3D12StreamOutputDesc, buffer_strides) == 16);
static_assert(offsetof(D3D12StreamOutputDesc, num_strides) == 24);
static_assert(offsetof(D3D12StreamOutputDesc, rasterized_stream) == 28);

// D3D12_VIEW_INSTANCING_DESC (d3d12_xs.h:15875).
struct D3D12ViewInstancingDesc {
    uint32_t view_instance_count;
    uint32_t pad0;
    const void* view_instance_locations; // const D3D12_VIEW_INSTANCE_LOCATION*
    uint32_t flags;
    uint32_t pad1;
};
static_assert(sizeof(D3D12ViewInstancingDesc) == 24);
static_assert(alignof(D3D12ViewInstancingDesc) == 8);
static_assert(offsetof(D3D12ViewInstancingDesc, view_instance_locations) == 8);
static_assert(offsetof(D3D12ViewInstancingDesc, flags) == 16);

struct ShaderProgramRef {
    const void* guest_ptr = nullptr;
    uint64_t size_bytes = 0;
    uint64_t hash_fnv1a = 0;

    bool present() const noexcept { return guest_ptr != nullptr && size_bytes > 0; }
};

struct VertexInputElementDesc {
    std::string semantic_name;
    uint32_t semantic_index = 0;
    uint32_t dxgi_format = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t input_slot = 0;
    uint32_t aligned_byte_offset = 0;
    bool per_instance = false;
    uint32_t instance_data_step_rate = 0;
};

struct GraphicsPipelineDesc {
    // Typed RootLayout seam (Q38); populated by caller from the bound root-signature object.
    void* raw_root_signature = nullptr;
    RootLayout root_layout{};
    bool has_root_layout = false;

    // Shader stages identified by pointer + size + FNV-1a hash
    ShaderProgramRef vs{};
    ShaderProgramRef ps{};
    ShaderProgramRef ds{};
    ShaderProgramRef hs{};
    ShaderProgramRef gs{};
    ShaderProgramRef as{}; // subobject type 0x17
    ShaderProgramRef ms{}; // subobject type 0x18
    bool uses_mesh_pipeline = false;

    // Decoded raw D3D12 subobjects
    D3D12BlendDesc d3d_blend{};
    uint32_t sample_mask = 0xFFFFFFFFu;
    D3D12RasterizerDesc d3d_rasterizer{};
    D3D12DepthStencilDesc1 d3d_depth_stencil{};
    D3D12SampleDesc d3d_sample_desc{1u, 0u};
    uint32_t d3d_topology_type = 0; // 1=POINT, 2=LINE, 3=TRIANGLE, 4=PATCH, 0x13=console RECT_LIST
    D3D12RtFormatArray d3d_rt_formats{};
    uint32_t d3d_dsv_format = 0;
    uint32_t ib_strip_cut_value = 0;
    uint32_t node_mask = 0;
    uint32_t flags = 0;
    std::vector<VertexInputElementDesc> input_elements;

    // Mapped Vulkan 1.4 pipeline state as pure data (ready for vkCreateGraphicsPipelines in core)
    VkPipelineColorBlendAttachmentState vk_blend_attachments[8]{};
    VkPipelineColorBlendStateCreateInfo vk_blend_state{};
    VkPipelineRasterizationStateCreateInfo vk_raster_state{};
    VkPipelineDepthStencilStateCreateInfo vk_depth_stencil_state{};
    VkPipelineMultisampleStateCreateInfo vk_multisample_state{};
    VkSampleMask vk_sample_mask = 0xFFFFFFFFu;

    VkFormat vk_color_formats[8]{};
    uint32_t vk_color_format_count = 0;
    VkFormat vk_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat vk_stencil_format = VK_FORMAT_UNDEFINED;
    VkPipelineRenderingCreateInfo vk_rendering_info{};

    VkPrimitiveTopology vk_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool is_console_rect_list = false;

    std::vector<VkVertexInputAttributeDescription> vk_vertex_attributes;
    std::vector<VkVertexInputBindingDescription> vk_vertex_bindings;

    // Vulkan 1.3 core dynamic states so PSOs and GPL shader libraries stay independent of runtime draw, rasteriser,
    // and depth-stencil state (areas/design/pipeline-miss.md).
    static constexpr size_t kDynamicStateCount = 20;
    std::array<VkDynamicState, kDynamicStateCount> vk_dynamic_states{
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
        VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
    };

    // Subobject presence mask (bit i set if subobject type i was present in the stream)
    uint64_t subobjects_seen_mask = 0;
    uint32_t subobject_count = 0;
};

struct ComputePipelineDesc {
    void* raw_root_signature = nullptr;
    RootLayout root_layout{};
    bool has_root_layout = false;

    ShaderProgramRef cs{};
    uint32_t node_mask = 0;
    uint32_t flags = 0;
    bool has_cached_pso = false;
};

// Strict DXGI -> VkFormat mapping (returns VK_FORMAT_UNDEFINED if unknown).
VkFormat map_dxgi_format_strict(uint32_t dxgi_format) noexcept;
// The VkFormat a render target of `dxgi_format` is drawn in: map_dxgi_format_strict's, except A8_UNORM (65), whose one
// channel is alpha on the console (the colour export writes it from .a, its write mask bit is A, its blend is the alpha
// blend) and so is drawn in VK_FORMAT_A8_UNORM. R8_UNORM, which map_dxgi_format_strict gives for sampling, would take
// the export's .r instead (issue #4: the settings menu's masked content vanished). VkDeviceContext::render_format holds
// it in R8_UNORM on a card without A8 render targets.
VkFormat map_dxgi_render_target_format(uint32_t dxgi_format) noexcept;
// What a card's VK_FORMAT_A8_UNORM (optimal tiling) must do to hold A8_UNORM render targets: be drawn to and blended
// into, sampled with filtering, stored to (the game's render-target pool gives a group's flags, unordered access
// included, to all its textures: VkDeviceContext::prepare_image) and copied.
inline constexpr VkFormatFeatureFlags2 kA8RenderTargetFeatures =
    VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
    VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
// The format an A8_UNORM render target is held in, given the card's VK_FORMAT_A8_UNORM optimal-tiling features:
// VK_FORMAT_A8_UNORM with all of kA8RenderTargetFeatures, else R8_UNORM (the alpha is then drawn as red, as before).
VkFormat a8_render_target_format(VkFormatFeatureFlags2 a8_optimal_features) noexcept;
// Whether an image held in `held` keeps the console's bytes of DXGI format `dxgi_format` texel for texel, so raw copies,
// detiles and re-tiles move them unchanged: its own format, or A8_UNORM held as VK_FORMAT_A8_UNORM (one byte, as R8).
bool vk_format_holds_dxgi_bytes(VkFormat held, uint32_t dxgi_format) noexcept;
// Where a shader-resource view of DXGI format `dxgi_format`, made in `view_format`, finds each logical channel (R, G, B,
// A) of the D3D format, as VkComponentSwizzle values the view's Shader4ComponentMapping then picks from:
// - A8_UNORM in R8_UNORM (sampled textures, and render targets on a card without A8 ones): {0, 0, 0, R};
// - A8_UNORM in VK_FORMAT_A8_UNORM: identity, the format itself reads {0, 0, 0, A};
// - R8_UNORM / R8_TYPELESS of an A8_UNORM render target held in VK_FORMAT_A8_UNORM: {A, 0, 0, 1};
// - G8 stencil-plane views (DXGI 22, 47, 120) held in the stencil aspect: {0, R, 0, 1};
// - everything else: identity.
std::array<VkComponentSwizzle, 4> srv_channel_base(uint32_t dxgi_format, VkFormat view_format) noexcept;
bool dxgi_format_has_depth(uint32_t dxgi_format) noexcept;
bool dxgi_format_has_stencil(uint32_t dxgi_format) noexcept;
uint32_t dxgi_format_bytes_per_block(uint32_t dxgi_format, uint32_t* out_block_dim = nullptr) noexcept;

// Pure, thread-safe decoders. Stop loudly on unhandled subobject types, truncated streams, or unknown enums/formats.
void decode_graphics_pipeline_stream(const D3D12PipelineStateStreamDesc& stream_desc, GraphicsPipelineDesc& out,
                                     uint64_t caller_rip);
void decode_compute_pipeline_desc(const D3D12ComputePipelineStateDesc& desc, ComputePipelineDesc& out,
                                  uint64_t caller_rip);
// The Vulkan state of a description from its D3D-level fields (the d3d_* members, the input elements and the stage
// references): the second half of decode_graphics_pipeline_stream, also used by the prebuild's replay of captured
// descriptions (app/src/replay.cpp), so both give the same pipeline.
void map_graphics_pipeline_desc(GraphicsPipelineDesc& out, uint64_t caller_rip);

// Zeroes declared D3D12 ABI padding bytes in d3d_blend.render_target[*].pad[3] and d3d_depth_stencil.pad[2]
// so equivalent graphics pipeline descriptions share one canonical identity (GFX-B07).
void normalize_graphics_pipeline_padding(GraphicsPipelineDesc& desc) noexcept;

// Deterministic 64-bit hashes over decoded pipeline state + program identities for core deduplication.
// Independent of `root_layout` (callers mix the bound root-signature key separately).
// `hash_graphics_pipeline_desc` ignores declared ABI padding; `hash_graphics_pipeline_desc_legacy` preserves raw
// padding bytes solely for validating historical capture records created before normalization.
uint64_t hash_graphics_pipeline_desc(const GraphicsPipelineDesc& desc) noexcept;
uint64_t hash_graphics_pipeline_desc_legacy(const GraphicsPipelineDesc& desc) noexcept;
uint64_t hash_compute_pipeline_desc(const ComputePipelineDesc& desc) noexcept;

} // namespace host::gfx
