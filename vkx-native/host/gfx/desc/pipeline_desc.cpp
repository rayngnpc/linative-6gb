#include "gfx/desc/pipeline_desc.h"

#include <cstdio>
#include <cstring>

namespace host::gfx {

namespace {

uint64_t hash_shader_bytes(const void* ptr, uint64_t len) noexcept {
    if (!ptr || len == 0)
        return 0;
    const auto* b = static_cast<const uint8_t*>(ptr);
    uint64_t h = 14695981039346656037ull;
    for (uint64_t i = 0; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    h ^= len;
    h *= 1099511628211ull;
    return h;
}

ShaderProgramRef make_program_ref(const D3D12ShaderBytecode& bc) noexcept {
    ShaderProgramRef r{};
    if (bc.shader_bytecode && bc.bytecode_length > 0) {
        r.guest_ptr = bc.shader_bytecode;
        r.size_bytes = bc.bytecode_length;
        r.hash_fnv1a = hash_shader_bytes(bc.shader_bytecode, bc.bytecode_length);
    }
    return r;
}

[[noreturn]] void stop_bad_pso(const char* why, const char* what, uint32_t value, uint64_t caller_rip) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "PipelineDesc: %s (0x%x / %u)", what, value, value);
    stop_loudly_reason("pipeline_desc", why, buf, caller_rip);
}

VkBlendFactor map_blend_factor(uint32_t d3d, uint64_t caller_rip) {
    switch (d3d) {
    case 1:
        return VK_BLEND_FACTOR_ZERO;
    case 2:
        return VK_BLEND_FACTOR_ONE;
    case 3:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case 4:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 5:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case 6:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 7:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case 8:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 9:
        return VK_BLEND_FACTOR_DST_COLOR;
    case 10:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 11:
        return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 14:
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 15:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 16:
        return VK_BLEND_FACTOR_SRC1_COLOR;
    case 17:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 18:
        return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 19:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 20:
        return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 21:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default:
        stop_bad_pso("blend_factor", "unhandled D3D12_BLEND factor", d3d, caller_rip);
    }
}

VkBlendOp map_blend_op(uint32_t d3d, uint64_t caller_rip) {
    switch (d3d) {
    case 1:
        return VK_BLEND_OP_ADD;
    case 2:
        return VK_BLEND_OP_SUBTRACT;
    case 3:
        return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4:
        return VK_BLEND_OP_MIN;
    case 5:
        return VK_BLEND_OP_MAX;
    default:
        stop_bad_pso("blend_op", "unhandled D3D12_BLEND_OP", d3d, caller_rip);
    }
}

VkLogicOp map_logic_op(uint32_t d3d, uint64_t caller_rip) {
    switch (d3d) {
    case 0:
        return VK_LOGIC_OP_CLEAR;
    case 1:
        return VK_LOGIC_OP_SET;
    case 2:
        return VK_LOGIC_OP_COPY;
    case 3:
        return VK_LOGIC_OP_COPY_INVERTED;
    case 4:
        return VK_LOGIC_OP_NO_OP;
    case 5:
        return VK_LOGIC_OP_INVERT;
    case 6:
        return VK_LOGIC_OP_AND;
    case 7:
        return VK_LOGIC_OP_NAND;
    case 8:
        return VK_LOGIC_OP_OR;
    case 9:
        return VK_LOGIC_OP_NOR;
    case 10:
        return VK_LOGIC_OP_XOR;
    case 11:
        return VK_LOGIC_OP_EQUIVALENT;
    case 12:
        return VK_LOGIC_OP_AND_REVERSE;
    case 13:
        return VK_LOGIC_OP_AND_INVERTED;
    case 14:
        return VK_LOGIC_OP_OR_REVERSE;
    case 15:
        return VK_LOGIC_OP_OR_INVERTED;
    default:
        stop_bad_pso("logic_op", "unhandled D3D12_LOGIC_OP", d3d, caller_rip);
    }
}

VkCompareOp map_compare_op(uint32_t d3d, uint64_t caller_rip) {
    switch (d3d) {
    case 1:
        return VK_COMPARE_OP_NEVER;
    case 2:
        return VK_COMPARE_OP_LESS;
    case 3:
        return VK_COMPARE_OP_EQUAL;
    case 4:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 5:
        return VK_COMPARE_OP_GREATER;
    case 6:
        return VK_COMPARE_OP_NOT_EQUAL;
    case 7:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case 8:
        return VK_COMPARE_OP_ALWAYS;
    default:
        stop_bad_pso("compare_func", "unhandled D3D12_COMPARISON_FUNC", d3d, caller_rip);
    }
}

VkStencilOp map_stencil_op(uint32_t d3d, uint64_t caller_rip) {
    switch (d3d) {
    case 1:
        return VK_STENCIL_OP_KEEP;
    case 2:
        return VK_STENCIL_OP_ZERO;
    case 3:
        return VK_STENCIL_OP_REPLACE;
    case 4:
        return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 5:
        return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 6:
        return VK_STENCIL_OP_INVERT;
    case 7:
        return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 8:
        return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default:
        stop_bad_pso("stencil_op", "unhandled D3D12_STENCIL_OP", d3d, caller_rip);
    }
}

VkSampleCountFlagBits map_sample_count(uint32_t cnt, uint64_t caller_rip) {
    switch (cnt) {
    case 0:
    case 1:
        return VK_SAMPLE_COUNT_1_BIT;
    case 2:
        return VK_SAMPLE_COUNT_2_BIT;
    case 4:
        return VK_SAMPLE_COUNT_4_BIT;
    case 8:
        return VK_SAMPLE_COUNT_8_BIT;
    case 16:
        return VK_SAMPLE_COUNT_16_BIT;
    default:
        stop_bad_pso("sample_count", "unhandled DXGI_SAMPLE_DESC.Count", cnt, caller_rip);
    }
}

// Matches CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT<T, Type> (d3dx12_xs.h:2693).
template <typename T> struct PsoStreamSubobjectLayout {
    struct alignas(void*) Wire {
        uint32_t type;
        T payload;
    };
    static constexpr size_t kPayloadOffset = offsetof(Wire, payload);
    static constexpr size_t kPayloadSize = sizeof(T);
    static constexpr size_t kAlignedSize = sizeof(Wire);
};

static_assert(PsoStreamSubobjectLayout<void*>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<void*>::kAlignedSize == 16);
static_assert(PsoStreamSubobjectLayout<D3D12ShaderBytecode>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<D3D12ShaderBytecode>::kAlignedSize == 24);
static_assert(PsoStreamSubobjectLayout<D3D12StreamOutputDesc>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<D3D12StreamOutputDesc>::kAlignedSize == 40);
static_assert(PsoStreamSubobjectLayout<D3D12BlendDesc>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12BlendDesc>::kAlignedSize == 336);
static_assert(PsoStreamSubobjectLayout<uint32_t>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<uint32_t>::kAlignedSize == 8);
static_assert(PsoStreamSubobjectLayout<D3D12RasterizerDesc>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12RasterizerDesc>::kAlignedSize == 48);
static_assert(PsoStreamSubobjectLayout<D3D12DepthStencilDesc>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12DepthStencilDesc>::kAlignedSize == 56);
static_assert(PsoStreamSubobjectLayout<D3D12InputLayoutDesc>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<D3D12InputLayoutDesc>::kAlignedSize == 24);
static_assert(PsoStreamSubobjectLayout<D3D12RtFormatArray>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12RtFormatArray>::kAlignedSize == 40);
static_assert(PsoStreamSubobjectLayout<D3D12SampleDesc>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12SampleDesc>::kAlignedSize == 16);
static_assert(PsoStreamSubobjectLayout<D3D12CachedPipelineState>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<D3D12CachedPipelineState>::kAlignedSize == 24);
static_assert(PsoStreamSubobjectLayout<D3D12DepthStencilDesc1>::kPayloadOffset == 4 &&
              PsoStreamSubobjectLayout<D3D12DepthStencilDesc1>::kAlignedSize == 64);
static_assert(PsoStreamSubobjectLayout<D3D12ViewInstancingDesc>::kPayloadOffset == 8 &&
              PsoStreamSubobjectLayout<D3D12ViewInstancingDesc>::kAlignedSize == 32);
static_assert(offsetof(D3D12DepthStencilDesc1, depth_bounds_test_enable) == sizeof(D3D12DepthStencilDesc));

// Scarlett D3D12_PIPELINE_STATE_FLAGS (d3d12_xs.h:13698): TOOL_DEBUG (0x80000000) and Xbox flags.
constexpr uint32_t kKnownGraphicsPsoFlags = 0x00008000u | 0x00100000u | 0x00200000u | 0x00400000u | 0x80000000u;

// SDK defaults when subobjects are omitted from a graphics pipeline stream (d3dx12_xs.h:255, 330, 354, 3474).
constexpr D3D12RenderTargetBlendDesc kDefaultRtBlend{
    0,    // blend_enable = FALSE
    0,    // logic_op_enable = FALSE
    2u,   // src_blend = D3D12_BLEND_ONE
    1u,   // dest_blend = D3D12_BLEND_ZERO
    1u,   // blend_op = D3D12_BLEND_OP_ADD
    2u,   // src_blend_alpha = D3D12_BLEND_ONE
    1u,   // dest_blend_alpha = D3D12_BLEND_ZERO
    1u,   // blend_op_alpha = D3D12_BLEND_OP_ADD
    4u,   // logic_op = D3D12_LOGIC_OP_NOOP
    0xFu, // render_target_write_mask = D3D12_COLOR_WRITE_ENABLE_ALL
    {0, 0, 0},
};
constexpr D3D12BlendDesc kDefaultBlendDesc{
    0, // alpha_to_coverage_enable = FALSE
    0, // independent_blend_enable = FALSE
    {kDefaultRtBlend, kDefaultRtBlend, kDefaultRtBlend, kDefaultRtBlend, kDefaultRtBlend, kDefaultRtBlend,
     kDefaultRtBlend, kDefaultRtBlend},
};
constexpr D3D12RasterizerDesc kDefaultRasterizerDesc{
    3u,   // fill_mode = D3D12_FILL_MODE_SOLID
    3u,   // cull_mode = D3D12_CULL_MODE_BACK
    0,    // front_counter_clockwise = FALSE
    0,    // depth_bias = 0
    0.0f, // depth_bias_clamp = 0.0f
    0.0f, // slope_scaled_depth_bias = 0.0f
    1,    // depth_clip_enable = TRUE
    0,    // multisample_enable = FALSE
    0,    // antialiased_line_enable = FALSE
    0u,   // forced_sample_count = 0
    0u,   // conservative_raster = OFF
};
constexpr D3D12DepthStencilOpDesc kDefaultStencilOp{
    1u, // stencil_fail_op = D3D12_STENCIL_OP_KEEP
    1u, // stencil_depth_fail_op = D3D12_STENCIL_OP_KEEP
    1u, // stencil_pass_op = D3D12_STENCIL_OP_KEEP
    8u, // stencil_func = D3D12_COMPARISON_FUNC_ALWAYS
};
constexpr D3D12DepthStencilDesc1 kDefaultDepthStencilDesc{
    0,    // depth_enable = FALSE (enabled after decode if DSVFormat != UNKNOWN)
    1u,   // depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL
    2u,   // depth_func = D3D12_COMPARISON_FUNC_LESS
    0,    // stencil_enable = FALSE
    0xFF, // stencil_read_mask = D3D12_DEFAULT_STENCIL_READ_MASK
    0xFF, // stencil_write_mask = D3D12_DEFAULT_STENCIL_WRITE_MASK
    {0, 0}, kDefaultStencilOp, kDefaultStencilOp,
    0, // depth_bounds_test_enable = FALSE
};

// Maps versioned subobject tags onto their canonical base slot for duplicate/conflict detection (d3dx12_xs.h:3540).
uint32_t base_subobject_type(uint32_t stype) noexcept {
    switch (stype) {
    case kPsoSubobjectDepthStencil1:
    case kPsoSubobjectDepthStencil2:
        return kPsoSubobjectDepthStencil;
    case kPsoSubobjectRasterizer1:
    case kPsoSubobjectRasterizer2:
        return kPsoSubobjectRasterizer;
    default:
        return stype;
    }
}

void fnv1a_mix(uint64_t& h, const void* data, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
}

template <typename T> void fnv1a_pod(uint64_t& h, const T& v) noexcept {
    fnv1a_mix(h, &v, sizeof(T));
}

void fnv1a_prog(uint64_t& h, const ShaderProgramRef& p) noexcept {
    fnv1a_pod(h, p.size_bytes);
    fnv1a_pod(h, p.hash_fnv1a);
}

} // namespace

VkFormat map_dxgi_format_strict(uint32_t dxgi) noexcept {
    switch (dxgi) {
    case 0:
        return VK_FORMAT_UNDEFINED;
    case 1:
    case 2:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 3:
        return VK_FORMAT_R32G32B32A32_UINT;
    case 4:
        return VK_FORMAT_R32G32B32A32_SINT;
    case 5:
    case 6:
        return VK_FORMAT_R32G32B32_SFLOAT;
    case 7:
        return VK_FORMAT_R32G32B32_UINT;
    case 8:
        return VK_FORMAT_R32G32B32_SINT;
    case 9:
    case 10:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 11:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case 12:
        return VK_FORMAT_R16G16B16A16_UINT;
    case 13:
        return VK_FORMAT_R16G16B16A16_SNORM;
    case 14:
        return VK_FORMAT_R16G16B16A16_SINT;
    case 15:
    case 16:
        return VK_FORMAT_R32G32_SFLOAT;
    case 17:
        return VK_FORMAT_R32G32_UINT;
    case 18:
        return VK_FORMAT_R32G32_SINT;
    case 19:
    case 20:
        return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case 23:
    case 24:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 25:
        return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case 26:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 27:
    case 28:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case 29:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case 30:
        return VK_FORMAT_R8G8B8A8_UINT;
    case 31:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case 32:
        return VK_FORMAT_R8G8B8A8_SINT;
    case 33:
    case 34:
        return VK_FORMAT_R16G16_SFLOAT;
    case 35:
        return VK_FORMAT_R16G16_UNORM;
    case 36:
        return VK_FORMAT_R16G16_UINT;
    case 37:
        return VK_FORMAT_R16G16_SNORM;
    case 38:
        return VK_FORMAT_R16G16_SINT;
    case 39:
    case 41:
        return VK_FORMAT_R32_SFLOAT;
    case 40:
        return VK_FORMAT_D32_SFLOAT;
    case 42:
        return VK_FORMAT_R32_UINT;
    case 43:
        return VK_FORMAT_R32_SINT;
    case 44:
    case 45:
        return VK_FORMAT_D24_UNORM_S8_UINT;
    case 48:
    case 49:
        return VK_FORMAT_R8G8_UNORM;
    case 50:
        return VK_FORMAT_R8G8_UINT;
    case 51:
        return VK_FORMAT_R8G8_SNORM;
    case 52:
        return VK_FORMAT_R8G8_SINT;
    case 53:
    case 54:
        return VK_FORMAT_R16_SFLOAT;
    case 55:
        return VK_FORMAT_D16_UNORM;
    case 118: // the console's D16_UNORM_S8_UINT (a card without it takes VkDeviceContext::device_format's stand-in)
        return VK_FORMAT_D16_UNORM_S8_UINT;
    case 56:
        return VK_FORMAT_R16_UNORM;
    case 57:
        return VK_FORMAT_R16_UINT;
    case 58:
        return VK_FORMAT_R16_SNORM;
    case 59:
        return VK_FORMAT_R16_SINT;
    case 60:
    case 61:
        return VK_FORMAT_R8_UNORM;
    case 62:
        return VK_FORMAT_R8_UINT;
    case 63:
        return VK_FORMAT_R8_SNORM;
    case 64:
        return VK_FORMAT_R8_SINT;
    case 65:
        return VK_FORMAT_R8_UNORM;
    case 67:
        return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case 70:
    case 71:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case 72:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case 73:
    case 74:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case 75:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case 76:
    case 77:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case 78:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case 79:
    case 80:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case 81:
        return VK_FORMAT_BC4_SNORM_BLOCK;
    case 82:
    case 83:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case 84:
        return VK_FORMAT_BC5_SNORM_BLOCK;
    case 85:
        return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case 86:
        return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    case 115: // B4G4R4A4_UNORM: B in bits 3:0, A in 15:12, as Vulkan's A4R4G4B4 packs them
        return VK_FORMAT_A4R4G4B4_UNORM_PACK16;
    case 87:
    case 90:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case 91:
        return VK_FORMAT_B8G8R8A8_SRGB;
    case 94:
    case 95:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case 96:
        return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case 97:
    case 98:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case 99:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

bool dxgi_format_has_depth(uint32_t dxgi) noexcept {
    return dxgi == 20u || dxgi == 40u || dxgi == 45u || dxgi == 55u || dxgi == 19u || dxgi == 44u || dxgi == 118u;
}

bool dxgi_format_has_stencil(uint32_t dxgi) noexcept {
    return dxgi == 20u || dxgi == 45u || dxgi == 19u || dxgi == 44u || dxgi == 118u;
}

VkFormat map_dxgi_render_target_format(uint32_t dxgi) noexcept {
    return dxgi == 65u ? VK_FORMAT_A8_UNORM : map_dxgi_format_strict(dxgi);
}

VkFormat a8_render_target_format(VkFormatFeatureFlags2 a8_optimal_features) noexcept {
    return (a8_optimal_features & kA8RenderTargetFeatures) == kA8RenderTargetFeatures ? VK_FORMAT_A8_UNORM
                                                                                        : VK_FORMAT_R8_UNORM;
}

bool vk_format_holds_dxgi_bytes(VkFormat held, uint32_t dxgi) noexcept {
    return held == map_dxgi_format_strict(dxgi) || (dxgi == 65u && held == VK_FORMAT_A8_UNORM);
}

std::array<VkComponentSwizzle, 4> srv_channel_base(uint32_t dxgi, VkFormat view_format) noexcept {
    constexpr VkComponentSwizzle R = VK_COMPONENT_SWIZZLE_R, G = VK_COMPONENT_SWIZZLE_G, B = VK_COMPONENT_SWIZZLE_B,
                                 A = VK_COMPONENT_SWIZZLE_A, Z = VK_COMPONENT_SWIZZLE_ZERO,
                                 O = VK_COMPONENT_SWIZZLE_ONE;
    if (view_format == VK_FORMAT_A8_UNORM) {
        if (dxgi == 60u || dxgi == 61u)
            return {A, Z, Z, O};
        return {R, G, B, A};
    }
    if (dxgi == 65u)
        return {Z, Z, Z, R};
    if (dxgi == 22u || dxgi == 47u || dxgi == 120u)
        return {Z, R, Z, O};
    return {R, G, B, A};
}

uint32_t dxgi_format_bytes_per_block(uint32_t dxgi, uint32_t* out_block_dim) noexcept {
    uint32_t dim = 1;
    uint32_t bpb = 4;
    switch (dxgi) {
    case 1:
    case 2:
    case 3:
    case 4:
        bpb = 16;
        break;
    case 5:
    case 6:
    case 7:
    case 8:
        bpb = 12;
        break;
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 15:
    case 16:
    case 17:
    case 18:
    case 19:
    case 20:
        bpb = 8;
        break;
    case 48:
    case 49:
    case 50:
    case 51:
    case 52:
    case 53:
    case 54:
    case 55:
    case 56:
    case 57:
    case 58:
    case 59:
    case 85:
    case 86:
    case 115:
        bpb = 2;
        break;
    case 60:
    case 61:
    case 62:
    case 63:
    case 64:
    case 65:
        bpb = 1;
        break;
    case 70:
    case 71:
    case 72:
    case 79:
    case 80:
    case 81:
        dim = 4;
        bpb = 8;
        break;
    case 73:
    case 74:
    case 75:
    case 76:
    case 77:
    case 78:
    case 82:
    case 83:
    case 84:
    case 94:
    case 95:
    case 96:
    case 97:
    case 98:
    case 99:
        dim = 4;
        bpb = 16;
        break;
    default:
        bpb = 4;
        break;
    }
    if (out_block_dim)
        *out_block_dim = dim;
    return bpb;
}

void decode_graphics_pipeline_stream(const D3D12PipelineStateStreamDesc& stream_desc, GraphicsPipelineDesc& out,
                                     uint64_t caller_rip) {
    out = GraphicsPipelineDesc{};
    if (!stream_desc.stream || stream_desc.size_in_bytes < 8u)
        stop_bad_pso("stream_truncated", "null or truncated pipeline stream",
                     static_cast<uint32_t>(stream_desc.size_in_bytes), caller_rip);

    const auto* base = static_cast<const uint8_t*>(stream_desc.stream);
    const size_t total = static_cast<size_t>(stream_desc.size_in_bytes);

    uint32_t seen_base_mask = 0;
    size_t pos = 0;
    while (pos < total) {
        if (total - pos < 8u)
            stop_bad_pso("subobject_header_truncated", "truncated subobject header", static_cast<uint32_t>(pos),
                         caller_rip);

        uint32_t stype = 0;
        std::memcpy(&stype, base + pos, sizeof(uint32_t));

        const uint32_t base_type = base_subobject_type(stype);
        if (base_type < 32u) {
            const uint32_t bit = 1u << base_type;
            if ((seen_base_mask & bit) != 0)
                stop_bad_pso("duplicate_subobject", "duplicate pipeline stream subobject type", stype, caller_rip);
            seen_base_mask |= bit;
        }
        if (stype < 64u)
            out.subobjects_seen_mask |= (1ull << stype);
        ++out.subobject_count;

        auto read_payload = [&]<typename T>(T& dst) {
            using L = PsoStreamSubobjectLayout<T>;
            if (L::kAlignedSize > total - pos)
                stop_bad_pso("truncated_payload", "truncated subobject payload for type", stype, caller_rip);
            std::memcpy(&dst, base + pos + L::kPayloadOffset, L::kPayloadSize);
            pos += L::kAlignedSize;
        };

        switch (stype) {
        case kPsoSubobjectRootSignature: {
            read_payload(out.raw_root_signature);
            break;
        }
        case kPsoSubobjectVs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.vs = make_program_ref(bc);
            break;
        }
        case kPsoSubobjectPs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.ps = make_program_ref(bc);
            break;
        }
        case kPsoSubobjectDs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.ds = make_program_ref(bc);
            break;
        }
        case kPsoSubobjectHs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.hs = make_program_ref(bc);
            break;
        }
        case kPsoSubobjectGs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.gs = make_program_ref(bc);
            break;
        }
        case kPsoSubobjectCs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            if (bc.shader_bytecode != nullptr || bc.bytecode_length != 0)
                stop_bad_pso("cs_in_graphics", "non-empty CS subobject in graphics pipeline stream", stype, caller_rip);
            break;
        }
        case kPsoSubobjectStreamOutput: {
            D3D12StreamOutputDesc so{};
            read_payload(so);
            if (so.so_declaration != nullptr || so.num_entries != 0 || so.buffer_strides != nullptr ||
                so.num_strides != 0 || so.rasterized_stream != 0) {
                const uint32_t diag =
                    so.num_entries ? so.num_entries : (so.num_strides ? so.num_strides : so.rasterized_stream);
                stop_bad_pso("nonempty_stream_output", "unsupported non-empty STREAM_OUTPUT subobject", diag,
                             caller_rip);
            }
            break;
        }
        case kPsoSubobjectBlend: {
            read_payload(out.d3d_blend);
            break;
        }
        case kPsoSubobjectSampleMask: {
            read_payload(out.sample_mask);
            break;
        }
        case kPsoSubobjectRasterizer: {
            read_payload(out.d3d_rasterizer);
            break;
        }
        case kPsoSubobjectDepthStencil: {
            D3D12DepthStencilDesc ds0{};
            read_payload(ds0);
            std::memcpy(&out.d3d_depth_stencil, &ds0, sizeof(ds0));
            out.d3d_depth_stencil.depth_bounds_test_enable = 0;
            break;
        }
        case kPsoSubobjectInputLayout: {
            D3D12InputLayoutDesc il{};
            read_payload(il);
            if (il.num_elements > 64u)
                stop_bad_pso("input_layout_count", "unreasonable INPUT_LAYOUT element count", il.num_elements,
                             caller_rip);
            if (il.num_elements > 0 && !il.input_element_descs)
                stop_bad_pso("input_layout_null", "null INPUT_LAYOUT element pointer", il.num_elements, caller_rip);
            out.input_elements.clear();
            out.input_elements.reserve(il.num_elements);
            for (uint32_t i = 0; i < il.num_elements; ++i) {
                const auto& e = il.input_element_descs[i];
                VkFormat vkf = map_dxgi_format_strict(e.format);
                if (e.format != 0 && vkf == VK_FORMAT_UNDEFINED)
                    stop_bad_pso("input_layout_format", "unknown DXGI format in INPUT_LAYOUT", e.format, caller_rip);
                if (e.input_slot_class > 1u)
                    stop_bad_pso("input_classification", "unhandled D3D12_INPUT_CLASSIFICATION", e.input_slot_class,
                                 caller_rip);
                VertexInputElementDesc ve{};
                ve.semantic_name = e.semantic_name ? e.semantic_name : "";
                ve.semantic_index = e.semantic_index;
                ve.dxgi_format = e.format;
                ve.vk_format = vkf;
                ve.input_slot = e.input_slot;
                ve.aligned_byte_offset = e.aligned_byte_offset;
                ve.per_instance = (e.input_slot_class == 1u);
                ve.instance_data_step_rate = e.instance_data_step_rate;
                out.input_elements.push_back(std::move(ve));
            }
            break;
        }
        case kPsoSubobjectIbStripCutValue: {
            uint32_t cut = 0;
            read_payload(cut);
            if (cut > kIbStripCut0xFFFFFFFF)
                stop_bad_pso("ib_strip_cut", "unhandled D3D12_INDEX_BUFFER_STRIP_CUT_VALUE", cut, caller_rip);
            out.ib_strip_cut_value = cut;
            break;
        }
        case kPsoSubobjectPrimitiveTopology: {
            read_payload(out.d3d_topology_type);
            break;
        }
        case kPsoSubobjectRenderTargetFormats: {
            read_payload(out.d3d_rt_formats);
            break;
        }
        case kPsoSubobjectDepthStencilFormat: {
            read_payload(out.d3d_dsv_format);
            break;
        }
        case kPsoSubobjectSampleDesc: {
            read_payload(out.d3d_sample_desc);
            break;
        }
        case kPsoSubobjectNodeMask: {
            read_payload(out.node_mask);
            break;
        }
        case kPsoSubobjectCachedPso: {
            D3D12CachedPipelineState cached{};
            read_payload(cached);
            (void)cached;
            break;
        }
        case kPsoSubobjectFlags: {
            uint32_t flags = 0;
            read_payload(flags);
            if ((flags & ~kKnownGraphicsPsoFlags) != 0)
                stop_bad_pso("graphics_flags", "unhandled D3D12_PIPELINE_STATE_FLAGS in graphics PSO", flags,
                             caller_rip);
            out.flags = flags;
            break;
        }
        case kPsoSubobjectDepthStencil1: {
            read_payload(out.d3d_depth_stencil);
            break;
        }
        case kPsoSubobjectViewInstancing: {
            D3D12ViewInstancingDesc vi{};
            read_payload(vi);
            if (vi.view_instance_count != 0 || vi.view_instance_locations != nullptr || vi.flags != 0) {
                stop_bad_pso("view_instancing", "unsupported non-empty VIEW_INSTANCING subobject",
                             vi.view_instance_count ? vi.view_instance_count : vi.flags, caller_rip);
            }
            break;
        }
        case kPsoSubobjectAs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.as = make_program_ref(bc);
            if (out.as.present())
                out.uses_mesh_pipeline = true;
            break;
        }
        case kPsoSubobjectMs: {
            D3D12ShaderBytecode bc{};
            read_payload(bc);
            out.ms = make_program_ref(bc);
            if (out.ms.present())
                out.uses_mesh_pipeline = true;
            break;
        }
        case kPsoSubobjectXboxPixelShaderOptions:
        case kPsoSubobjectXboxDepthStencilOptions:
        case kPsoSubobjectXboxGraphicsShaderLimits:
        case kPsoSubobjectXboxTessellationParameters:
        case kPsoSubobjectXboxComputeShaderLimits:
        case kPsoSubobjectDepthStencil2:
        case kPsoSubobjectRasterizer1:
        case kPsoSubobjectRasterizer2:
            stop_bad_pso("unsupported_extension", "unsupported graphics pipeline stream extension subobject", stype,
                         caller_rip);
        default:
            stop_bad_pso("unknown_subobject", "unhandled graphics pipeline stream subobject type", stype, caller_rip);
        }
    }

    // Apply Scarlett SDK defaults for omitted subobjects (d3dx12_xs.h:255, 330, 354, 2687, 3474).
    if ((seen_base_mask & (1u << kPsoSubobjectBlend)) == 0)
        out.d3d_blend = kDefaultBlendDesc;
    if ((seen_base_mask & (1u << kPsoSubobjectRasterizer)) == 0)
        out.d3d_rasterizer = kDefaultRasterizerDesc;
    if ((seen_base_mask & (1u << kPsoSubobjectDepthStencil)) == 0) {
        out.d3d_depth_stencil = kDefaultDepthStencilDesc;
        if (out.d3d_dsv_format != 0)
            out.d3d_depth_stencil.depth_enable = 1;
    }
    if ((seen_base_mask & (1u << kPsoSubobjectPrimitiveTopology)) == 0)
        out.d3d_topology_type = 3u; // D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE

    normalize_graphics_pipeline_padding(out);
    map_graphics_pipeline_desc(out, caller_rip);
}

void map_graphics_pipeline_desc(GraphicsPipelineDesc& out, uint64_t caller_rip) {
    if (out.ib_strip_cut_value > kIbStripCut0xFFFFFFFF)
        stop_bad_pso("ib_strip_cut", "unhandled D3D12_INDEX_BUFFER_STRIP_CUT_VALUE", out.ib_strip_cut_value,
                     caller_rip);

    // 1. Render target & depth/stencil formats
    if (out.d3d_rt_formats.num_render_targets > 8u)
        stop_bad_pso("rtv_count", "NumRenderTargets > 8", out.d3d_rt_formats.num_render_targets, caller_rip);
    out.vk_color_format_count = out.d3d_rt_formats.num_render_targets;
    for (uint32_t i = 0; i < out.vk_color_format_count; ++i) {
        const uint32_t fmt = out.d3d_rt_formats.rt_formats[i];
        VkFormat vkf = map_dxgi_render_target_format(fmt);
        if (fmt != 0 && vkf == VK_FORMAT_UNDEFINED)
            stop_bad_pso("rtv_format", "unknown RTV DXGI_FORMAT", fmt, caller_rip);
        out.vk_color_formats[i] = vkf;
    }

    if (out.d3d_dsv_format != 0) {
        VkFormat dsv_vk = map_dxgi_format_strict(out.d3d_dsv_format);
        if (dsv_vk == VK_FORMAT_UNDEFINED || !dxgi_format_has_depth(out.d3d_dsv_format))
            stop_bad_pso("dsv_format", "unknown or non-depth DSV DXGI_FORMAT", out.d3d_dsv_format, caller_rip);
        out.vk_depth_format = dsv_vk;
        out.vk_stencil_format = dxgi_format_has_stencil(out.d3d_dsv_format) ? dsv_vk : VK_FORMAT_UNDEFINED;
    }

    out.vk_rendering_info = {};
    out.vk_rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    out.vk_rendering_info.colorAttachmentCount = out.vk_color_format_count;
    out.vk_rendering_info.pColorAttachmentFormats = out.vk_color_formats;
    out.vk_rendering_info.depthAttachmentFormat = out.vk_depth_format;
    out.vk_rendering_info.stencilAttachmentFormat = out.vk_stencil_format;

    // 2. Primitive topology (including console rect-list 0x13 verified at 0x14086f090)
    switch (out.d3d_topology_type) {
    case 0:
    case 3:
        out.vk_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        break;
    case 1:
        out.vk_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        break;
    case 2:
        out.vk_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        break;
    case 4:
        out.vk_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        break;
    case 0x13:
        out.vk_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        out.is_console_rect_list = true;
        break;
    default:
        stop_bad_pso("topology_type", "unhandled D3D12_PRIMITIVE_TOPOLOGY_TYPE", out.d3d_topology_type, caller_rip);
    }

    // 3. Color blend state
    const bool ind_blend = (out.d3d_blend.independent_blend_enable != 0);
    bool any_logic_op = false;
    VkLogicOp mapped_logic_op = VK_LOGIC_OP_NO_OP;
    for (uint32_t i = 0; i < 8u; ++i) {
        const auto& src = out.d3d_blend.render_target[ind_blend ? i : 0u];
        auto& dst = out.vk_blend_attachments[i];
        dst = {};
        dst.colorWriteMask = static_cast<VkColorComponentFlags>(src.render_target_write_mask & 0xFu);
        if (src.blend_enable != 0) {
            dst.blendEnable = VK_TRUE;
            dst.srcColorBlendFactor = map_blend_factor(src.src_blend, caller_rip);
            dst.dstColorBlendFactor = map_blend_factor(src.dest_blend, caller_rip);
            dst.colorBlendOp = map_blend_op(src.blend_op, caller_rip);
            dst.srcAlphaBlendFactor = map_blend_factor(src.src_blend_alpha, caller_rip);
            dst.dstAlphaBlendFactor = map_blend_factor(src.dest_blend_alpha, caller_rip);
            dst.alphaBlendOp = map_blend_op(src.blend_op_alpha, caller_rip);
        } else {
            dst.blendEnable = VK_FALSE;
            dst.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            dst.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            dst.colorBlendOp = VK_BLEND_OP_ADD;
            dst.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            dst.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            dst.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        if (src.logic_op_enable != 0) {
            any_logic_op = true;
            mapped_logic_op = map_logic_op(src.logic_op, caller_rip);
        }
    }
    out.vk_blend_state = {};
    out.vk_blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    out.vk_blend_state.logicOpEnable = any_logic_op ? VK_TRUE : VK_FALSE;
    out.vk_blend_state.logicOp = mapped_logic_op;
    out.vk_blend_state.attachmentCount = out.vk_color_format_count;
    out.vk_blend_state.pAttachments = out.vk_blend_attachments;

    // 4. Rasterizer state
    out.vk_raster_state = {};
    out.vk_raster_state.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    out.vk_raster_state.depthClampEnable = (out.d3d_rasterizer.depth_clip_enable == 0) ? VK_TRUE : VK_FALSE;
    out.vk_raster_state.rasterizerDiscardEnable = VK_FALSE;
    if (out.d3d_rasterizer.fill_mode == 2u) {
        out.vk_raster_state.polygonMode = VK_POLYGON_MODE_LINE;
    } else if (out.d3d_rasterizer.fill_mode == 3u) {
        out.vk_raster_state.polygonMode = VK_POLYGON_MODE_FILL;
    } else {
        stop_bad_pso("fill_mode", "unhandled D3D12_FILL_MODE", out.d3d_rasterizer.fill_mode, caller_rip);
    }
    if (out.d3d_rasterizer.cull_mode == 1u) {
        out.vk_raster_state.cullMode = VK_CULL_MODE_NONE;
    } else if (out.d3d_rasterizer.cull_mode == 2u) {
        out.vk_raster_state.cullMode = VK_CULL_MODE_FRONT_BIT;
    } else if (out.d3d_rasterizer.cull_mode == 3u) {
        out.vk_raster_state.cullMode = VK_CULL_MODE_BACK_BIT;
    } else {
        stop_bad_pso("cull_mode", "unhandled D3D12_CULL_MODE", out.d3d_rasterizer.cull_mode, caller_rip);
    }
    out.vk_raster_state.frontFace =
        (out.d3d_rasterizer.front_counter_clockwise != 0) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    out.vk_raster_state.depthBiasEnable =
        (out.d3d_rasterizer.depth_bias != 0 || out.d3d_rasterizer.slope_scaled_depth_bias != 0.0f) ? VK_TRUE : VK_FALSE;
    out.vk_raster_state.depthBiasConstantFactor = static_cast<float>(out.d3d_rasterizer.depth_bias);
    out.vk_raster_state.depthBiasClamp = out.d3d_rasterizer.depth_bias_clamp;
    out.vk_raster_state.depthBiasSlopeFactor = out.d3d_rasterizer.slope_scaled_depth_bias;
    out.vk_raster_state.lineWidth = 1.0f;
    if (out.d3d_rasterizer.conservative_raster > 1u)
        stop_bad_pso("conservative_raster", "unhandled D3D12_CONSERVATIVE_RASTERIZATION_MODE",
                     out.d3d_rasterizer.conservative_raster, caller_rip);

    // 5. Depth-stencil1 state
    out.vk_depth_stencil_state = {};
    out.vk_depth_stencil_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    out.vk_depth_stencil_state.depthTestEnable = (out.d3d_depth_stencil.depth_enable != 0) ? VK_TRUE : VK_FALSE;
    out.vk_depth_stencil_state.depthWriteEnable =
        (out.d3d_depth_stencil.depth_enable != 0 && out.d3d_depth_stencil.depth_write_mask != 0) ? VK_TRUE : VK_FALSE;
    if (out.d3d_depth_stencil.depth_write_mask > 1u)
        stop_bad_pso("depth_write_mask", "unhandled D3D12_DEPTH_WRITE_MASK", out.d3d_depth_stencil.depth_write_mask,
                     caller_rip);
    out.vk_depth_stencil_state.depthCompareOp = (out.d3d_depth_stencil.depth_enable != 0)
                                                    ? map_compare_op(out.d3d_depth_stencil.depth_func, caller_rip)
                                                    : VK_COMPARE_OP_ALWAYS;
    out.vk_depth_stencil_state.depthBoundsTestEnable =
        (out.d3d_depth_stencil.depth_bounds_test_enable != 0) ? VK_TRUE : VK_FALSE;
    out.vk_depth_stencil_state.minDepthBounds = 0.0f;
    out.vk_depth_stencil_state.maxDepthBounds = 1.0f;
    out.vk_depth_stencil_state.stencilTestEnable = (out.d3d_depth_stencil.stencil_enable != 0) ? VK_TRUE : VK_FALSE;
    if (out.d3d_depth_stencil.stencil_enable != 0) {
        auto map_face = [&](const D3D12DepthStencilOpDesc& src) {
            VkStencilOpState st{};
            st.failOp = map_stencil_op(src.stencil_fail_op, caller_rip);
            st.depthFailOp = map_stencil_op(src.stencil_depth_fail_op, caller_rip);
            st.passOp = map_stencil_op(src.stencil_pass_op, caller_rip);
            st.compareOp = map_compare_op(src.stencil_func, caller_rip);
            st.compareMask = out.d3d_depth_stencil.stencil_read_mask;
            st.writeMask = out.d3d_depth_stencil.stencil_write_mask;
            st.reference = 0;
            return st;
        };
        out.vk_depth_stencil_state.front = map_face(out.d3d_depth_stencil.front_face);
        out.vk_depth_stencil_state.back = map_face(out.d3d_depth_stencil.back_face);
    }

    // 6. Multisample state
    out.vk_sample_mask = out.sample_mask;
    out.vk_multisample_state = {};
    out.vk_multisample_state.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    out.vk_multisample_state.rasterizationSamples = map_sample_count(out.d3d_sample_desc.count, caller_rip);
    out.vk_multisample_state.alphaToCoverageEnable = (out.d3d_blend.alpha_to_coverage_enable != 0) ? VK_TRUE : VK_FALSE;
    out.vk_multisample_state.pSampleMask = &out.vk_sample_mask;

    // 7. Vertex input attributes & bindings
    out.vk_vertex_attributes.clear();
    out.vk_vertex_bindings.clear();
    uint32_t running_off[32]{};
    bool slot_seen[32]{};
    for (uint32_t i = 0; i < out.input_elements.size(); ++i) {
        auto& ve = out.input_elements[i];
        const uint32_t slot = ve.input_slot;
        if (slot >= 32u)
            stop_bad_pso("input_slot", "INPUT_LAYOUT input_slot >= 32", slot, caller_rip);
        const uint32_t elem_bytes = dxgi_format_bytes_per_block(ve.dxgi_format);
        uint32_t off = ve.aligned_byte_offset;
        if (off == 0xFFFFFFFFu) {
            // D3D11.3 Functional Spec §4.4.6 Element Alignment: nearest power of 2 >= element width, capped at 4.
            const uint32_t align = (elem_bytes <= 1u) ? 1u : (elem_bytes == 2u) ? 2u : 4u;
            off = (running_off[slot] + align - 1u) & ~(align - 1u);
            ve.aligned_byte_offset = off;
        }
        running_off[slot] = off + elem_bytes;

        VkVertexInputAttributeDescription attr{};
        attr.location = i;
        attr.binding = slot;
        attr.format = ve.vk_format;
        attr.offset = off;
        out.vk_vertex_attributes.push_back(attr);

        if (!slot_seen[slot]) {
            slot_seen[slot] = true;
            VkVertexInputBindingDescription b{};
            b.binding = slot;
            b.stride = 0; // dynamic via VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE
            b.inputRate = ve.per_instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            out.vk_vertex_bindings.push_back(b);
        }
    }
}

void decode_compute_pipeline_desc(const D3D12ComputePipelineStateDesc& desc, ComputePipelineDesc& out,
                                  uint64_t caller_rip) {
    out = ComputePipelineDesc{};
    if ((desc.flags & ~1u) != 0)
        stop_bad_pso("compute_flags", "unhandled D3D12_PIPELINE_STATE_FLAGS in compute PSO", desc.flags, caller_rip);
    out.raw_root_signature = desc.root_signature;
    out.cs = make_program_ref(desc.cs);
    out.node_mask = desc.node_mask;
    out.flags = desc.flags;
    out.has_cached_pso = (desc.cached_pso.cached_blob != nullptr && desc.cached_pso.cached_blob_size_in_bytes > 0);
}

void normalize_graphics_pipeline_padding(GraphicsPipelineDesc& desc) noexcept {
    for (auto& rt : desc.d3d_blend.render_target) {
        rt.pad[0] = 0;
        rt.pad[1] = 0;
        rt.pad[2] = 0;
    }
    desc.d3d_depth_stencil.pad[0] = 0;
    desc.d3d_depth_stencil.pad[1] = 0;
}

namespace {
uint64_t hash_graphics_pipeline_desc_impl(const GraphicsPipelineDesc& desc, bool zero_abi_padding) noexcept {
    uint64_t h = 14695981039346656037ull;
    uint32_t kind = 1u;
    fnv1a_pod(h, kind);
    fnv1a_prog(h, desc.vs);
    fnv1a_prog(h, desc.ps);
    fnv1a_prog(h, desc.ds);
    fnv1a_prog(h, desc.hs);
    fnv1a_prog(h, desc.gs);
    fnv1a_prog(h, desc.as);
    fnv1a_prog(h, desc.ms);
    if (zero_abi_padding) {
        D3D12BlendDesc blend = desc.d3d_blend;
        for (auto& rt : blend.render_target)
            rt.pad[0] = rt.pad[1] = rt.pad[2] = 0;
        fnv1a_pod(h, blend);
    } else {
        fnv1a_pod(h, desc.d3d_blend);
    }
    fnv1a_pod(h, desc.sample_mask);
    fnv1a_pod(h, desc.d3d_rasterizer);
    if (zero_abi_padding) {
        D3D12DepthStencilDesc1 ds = desc.d3d_depth_stencil;
        ds.pad[0] = ds.pad[1] = 0;
        fnv1a_pod(h, ds);
    } else {
        fnv1a_pod(h, desc.d3d_depth_stencil);
    }
    fnv1a_pod(h, desc.d3d_sample_desc);
    fnv1a_pod(h, desc.d3d_topology_type);
    fnv1a_pod(h, desc.d3d_rt_formats);
    fnv1a_pod(h, desc.d3d_dsv_format);
    fnv1a_pod(h, desc.ib_strip_cut_value);
    fnv1a_pod(h, desc.flags);
    const uint64_t n_elems = desc.input_elements.size();
    fnv1a_pod(h, n_elems);
    for (const auto& ve : desc.input_elements) {
        const uint64_t slen = ve.semantic_name.size();
        fnv1a_pod(h, slen);
        for (char c : ve.semantic_name) {
            h ^= static_cast<uint8_t>(c);
            h *= 1099511628211ull;
        }
        fnv1a_pod(h, ve.semantic_index);
        fnv1a_pod(h, ve.dxgi_format);
        fnv1a_pod(h, ve.input_slot);
        fnv1a_pod(h, ve.aligned_byte_offset);
        const uint8_t per_inst = ve.per_instance ? 1u : 0u;
        fnv1a_pod(h, per_inst);
        fnv1a_pod(h, ve.instance_data_step_rate);
    }
    for (const auto& attr : desc.vk_vertex_attributes)
        fnv1a_pod(h, attr);
    for (const auto& bind : desc.vk_vertex_bindings)
        fnv1a_pod(h, bind);
    return h;
}
} // namespace

uint64_t hash_graphics_pipeline_desc(const GraphicsPipelineDesc& desc) noexcept {
    return hash_graphics_pipeline_desc_impl(desc, true);
}

uint64_t hash_graphics_pipeline_desc_legacy(const GraphicsPipelineDesc& desc) noexcept {
    return hash_graphics_pipeline_desc_impl(desc, false);
}

uint64_t hash_compute_pipeline_desc(const ComputePipelineDesc& desc) noexcept {
    uint64_t h = 14695981039346656037ull;
    uint32_t kind = 2u;
    fnv1a_pod(h, kind);
    fnv1a_prog(h, desc.cs);
    fnv1a_pod(h, desc.node_mask);
    fnv1a_pod(h, desc.flags);
    return h;
}

} // namespace host::gfx
