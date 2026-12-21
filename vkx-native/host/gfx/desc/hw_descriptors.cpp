#include "gfx/desc/hw_descriptors.h"
#include "gfx/desc/hw_descriptors_internal.h"
#include "gfx/native_binding_abi.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace host::gfx {

using hw_desc_detail::kGfx10Fmt32_32Uint;
using hw_desc_detail::kGfx10Fmt32Float;
using hw_desc_detail::kGfx10Fmt32Uint;
using hw_desc_detail::stop_hw_desc;

namespace {

inline uint32_t pack_swizzle(const uint8_t s[4]) noexcept {
    return (static_cast<uint32_t>(s[0]) & 7u) | ((static_cast<uint32_t>(s[1]) & 7u) << 3u) |
           ((static_cast<uint32_t>(s[2]) & 7u) << 6u) | ((static_cast<uint32_t>(s[3]) & 7u) << 9u);
}

inline uint32_t compose_component_mapping(const uint8_t base_swizzle[4], uint32_t mapping, uint64_t caller_rip) {
    // D3D12's explicit RRRR mapping sets ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES (0x1000), so mapping == 0 is always
    // an uninitialized/default mapping and maps identically to D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING (0x1688).
    if (mapping == 0u || mapping == kD3d12DefaultShader4ComponentMapping)
        return pack_swizzle(base_swizzle);
    uint32_t out = 0;
    for (uint32_t c = 0; c < 4u; ++c) {
        const uint32_t sel_code = (mapping >> (c * 3u)) & 7u;
        uint8_t sq = 0;
        if (sel_code <= 3u) {
            sq = base_swizzle[sel_code];
        } else if (sel_code == 4u) {
            sq = kSqSel0;
        } else if (sel_code == 5u) {
            sq = kSqSel1;
        } else {
            stop_hw_desc("component_mapping", "invalid D3D12 Shader4ComponentMapping channel code", mapping,
                         caller_rip);
        }
        out |= static_cast<uint32_t>(sq & 7u) << (c * 3u);
    }
    return out;
}

inline uint32_t pack_buf_word3(uint32_t dst_sel_12, uint16_t gfx10_fmt, SqBufOobSelect oob) noexcept {
    // SQ_BUF_RSRC_WORD3_gfx103:
    //   [11:0]  DST_SEL_X/Y/Z/W
    //   [18:12] FORMAT (7 bits)
    //   [22:21] INDEX_STRIDE = 0
    //   [23]    ADD_TID_ENABLE = 0
    //   [24]    RESOURCE_LEVEL = 1 (GFX10.3)
    //   [27:26] LLC_NOALLOC = 0
    //   [29:28] OOB_SELECT
    //   [31:30] TYPE = 0
    return (dst_sel_12 & 0xFFFu) | ((static_cast<uint32_t>(gfx10_fmt) & 0x7Fu) << 12u) | (1u << 24u) |
           ((static_cast<uint32_t>(oob) & 3u) << 28u);
}

HwBufferDescriptor encode_buffer_view_common(uint64_t view_gpu_va, uint32_t num_elements, uint32_t dxgi_format,
                                             uint32_t structure_byte_stride, uint32_t flags, uint32_t component_mapping,
                                             bool has_mapping, uint64_t caller_rip) {
    if (!is_canonical_gpu_va48(view_gpu_va))
        stop_hw_desc("buf_va_noncanonical", "buffer GPU VA is not canonical in 48 bits", view_gpu_va, caller_rip);
    if (view_gpu_va == 0 || num_elements == 0)
        return HwBufferDescriptor{{0u, 0u, 0u, 0u}};
    if ((flags & ~1u) != 0)
        stop_hw_desc("buf_view_flags", "unhandled D3D12 buffer view flags", flags, caller_rip);

    const bool is_raw = (flags & 1u) != 0;
    uint32_t stride = 0;
    uint32_t num_records = 0;
    uint16_t gfx10_fmt = 0;
    SqBufOobSelect oob = kSqOobRaw;
    static constexpr uint8_t kXyzw[4] = {kSqSelX, kSqSelY, kSqSelZ, kSqSelW};
    uint32_t dst_sel =
        has_mapping ? compose_component_mapping(kXyzw, component_mapping, caller_rip) : pack_swizzle(kXyzw);

    if (is_raw) {
        if (structure_byte_stride != 0)
            stop_hw_desc("raw_buf_stride", "raw buffer view has non-zero structure_byte_stride", structure_byte_stride,
                         caller_rip);
        // D3D12 raw buffers permit DXGI_FORMAT_R32_TYPELESS (39) or DXGI_FORMAT_UNKNOWN (0).
        if (dxgi_format != 0 && dxgi_format != 39u)
            stop_hw_desc("raw_buf_format", "raw buffer view has unexpected DXGI format (expected 0 or R32_TYPELESS=39)",
                         dxgi_format, caller_rip);
        if (num_elements > (UINT32_MAX / 4u))
            stop_hw_desc("raw_buf_overflow", "raw buffer byte count overflows 32 bits", num_elements, caller_rip);
        stride = 0;
        num_records = num_elements * 4u;
        gfx10_fmt = kGfx10Fmt32Float;
        oob = kSqOobRaw;
    } else if (structure_byte_stride != 0) {
        if (dxgi_format != 0)
            stop_hw_desc("structured_buf_format", "structured buffer view has non-zero DXGI format", dxgi_format,
                         caller_rip);
        if (structure_byte_stride > 0x3FFFu)
            stop_hw_desc("structured_buf_stride", "structured buffer stride exceeds 14-bit GFX10.3 STRIDE limit",
                         structure_byte_stride, caller_rip);
        stride = structure_byte_stride;
        num_records = num_elements;
        // Matches console driver (VS_Clear literal s3 = 0x11014fac: 32_UINT, OOB_SELECT_STRUCTURED, RESOURCE_LEVEL=1).
        gfx10_fmt = kGfx10Fmt32Uint;
        oob = kSqOobStructured;
    } else {
        if (dxgi_format == 0)
            stop_hw_desc("typed_buf_unknown_format", "typed buffer view has DXGI_FORMAT_UNKNOWN (0)", 0, caller_rip);
        const HwFormatInfo& fmt = dxgi_to_gfx10_buffer_format(dxgi_format, caller_rip);
        stride = fmt.bytes_per_element;
        num_records = num_elements;
        gfx10_fmt = fmt.gfx10_format;
        oob = kSqOobStructured;
        dst_sel = has_mapping ? compose_component_mapping(fmt.swizzle, component_mapping, caller_rip)
                              : pack_swizzle(fmt.swizzle);
    }

    HwBufferDescriptor out{};
    out.words[0] = static_cast<uint32_t>(view_gpu_va & 0xFFFFFFFFu);
    out.words[1] = static_cast<uint32_t>((view_gpu_va >> 32u) & 0xFFFFu) | ((stride & 0x3FFFu) << 16u);
    out.words[2] = num_records;
    out.words[3] = pack_buf_word3(dst_sel, gfx10_fmt, oob);
    return out;
}

inline uint32_t sample_count_log2(uint32_t samples, uint64_t caller_rip) {
    switch (samples) {
    case 0:
    case 1:
        return 0;
    case 2:
        return 1;
    case 4:
        return 2;
    case 8:
        return 3;
    case 16:
        return 4;
    default:
        stop_hw_desc("msaa_samples", "unsupported MSAA sample count", samples, caller_rip);
    }
}

inline uint32_t map_resource_sw_mode(const D3D12ResourceDesc& res_desc, uint64_t caller_rip) {
    if (res_desc.layout >= 0x100u && res_desc.layout <= 0x11Fu)
        return res_desc.layout & 0x1Fu;
    if (res_desc.layout == 1u) // D3D12_TEXTURE_LAYOUT_ROW_MAJOR
        return 0u;             // ADDR_SW_LINEAR
    if (res_desc.layout == 0u) {
        // D3D12_TEXTURE_LAYOUT_UNKNOWN -> default GFX10.3 non-XOR swizzle mode per dimension
        if (res_desc.dimension == 2u)
            return 0u; // 1D linear
        if (res_desc.dimension == 4u)
            return 5u; // 3D SW_4KB_S
        return 10u;    // 2D SW_64KB_D
    }
    stop_hw_desc("img_layout", "unhandled D3D12ResourceDesc.layout for image descriptor", res_desc.layout, caller_rip);
}

inline uint16_t float_to_u4_8(float v) noexcept {
    if (std::isnan(v) || v <= 0.0f)
        return 0u;
    const float clamped = std::min(v, 4095.0f / 256.0f);
    const auto q = static_cast<uint32_t>(std::lround(clamped * 256.0f));
    return static_cast<uint16_t>(std::min(q, 4095u));
}

inline int16_t float_to_s6_8(float v) noexcept {
    if (std::isnan(v))
        return 0;
    const float clamped = std::clamp(v, -8192.0f / 256.0f, 8191.0f / 256.0f);
    const auto q = static_cast<int32_t>(std::lround(clamped * 256.0f));
    return static_cast<int16_t>(std::clamp(q, -8192, 8191));
}

inline uint8_t map_d3d12_address_mode(uint32_t mode, uint64_t caller_rip) {
    switch (mode) {
    case 1:
        return kSqClampWrap;
    case 2:
        return kSqClampMirror;
    case 3:
        return kSqClampLastTexel;
    case 4:
        return kSqClampBorder;
    case 5:
        return kSqClampMirrorOnceLastTexel;
    default:
        stop_hw_desc("sampler_address_mode", "unhandled D3D12_TEXTURE_ADDRESS_MODE", mode, caller_rip);
    }
}

inline uint8_t map_d3d12_aniso_ratio(uint32_t max_anisotropy, uint64_t caller_rip) {
    if (max_anisotropy == 0 || max_anisotropy > 16u)
        stop_hw_desc("sampler_max_aniso", "invalid D3D12 sampler max_anisotropy (expected 1..16)", max_anisotropy,
                     caller_rip);
    if (max_anisotropy <= 1u)
        return 0;
    if (max_anisotropy <= 2u)
        return 1;
    if (max_anisotropy <= 4u)
        return 2;
    if (max_anisotropy <= 8u)
        return 3;
    return 4;
}

inline uint8_t map_d3d12_compare_func(uint32_t func, uint64_t caller_rip) {
    if (func == 0)
        return kSqCompareNever;
    if (func >= 1u && func <= 8u)
        return static_cast<uint8_t>(func - 1u);
    stop_hw_desc("sampler_compare_func", "unhandled D3D12_COMPARISON_FUNC in sampler", func, caller_rip);
}

} // namespace

// ---------------------------------------------------------------- Buffer encoders

uint64_t buffer_view_byte_offset(uint64_t first_element, uint32_t dxgi_format, uint32_t structure_byte_stride,
                                 uint32_t flags, uint64_t caller_rip) {
    if ((flags & ~1u) != 0)
        stop_hw_desc("buf_view_flags", "unhandled D3D12 buffer view flags", flags, caller_rip);
    uint64_t elem_bytes = 0;
    if ((flags & 1u) != 0) {
        if (structure_byte_stride != 0)
            stop_hw_desc("raw_buf_stride", "raw buffer view has non-zero structure_byte_stride", structure_byte_stride,
                         caller_rip);
        if (dxgi_format != 0 && dxgi_format != 39u)
            stop_hw_desc("raw_buf_format", "raw buffer view has unexpected DXGI format", dxgi_format, caller_rip);
        elem_bytes = 4u;
    } else if (structure_byte_stride != 0) {
        if (dxgi_format != 0)
            stop_hw_desc("structured_buf_format", "structured buffer view has non-zero DXGI format", dxgi_format,
                         caller_rip);
        elem_bytes = structure_byte_stride;
    } else {
        const HwFormatInfo& fmt = dxgi_to_gfx10_buffer_format(dxgi_format, caller_rip);
        elem_bytes = fmt.bytes_per_element;
    }
    if (elem_bytes != 0 && first_element > (UINT64_MAX / elem_bytes))
        stop_hw_desc("buf_offset_overflow", "buffer view byte offset overflow", first_element, caller_rip);
    return first_element * elem_bytes;
}

[[noreturn]] void stop_hw_desc_noncanonical_cbv(uint64_t view_gpu_va, uint64_t caller_rip) {
    stop_hw_desc("cbv_va_noncanonical", "CBV GPU VA is not canonical in 48 bits", view_gpu_va, caller_rip);
}

HwBufferDescriptor encode_buffer_srv_descriptor(const D3D12ShaderResourceViewDesc& desc, uint64_t view_gpu_va,
                                                uint64_t caller_rip) {
    if (desc.view_dimension != 1u)
        stop_hw_desc("buf_srv_dim", "encode_buffer_srv_descriptor called with non-buffer view_dimension",
                     desc.view_dimension, caller_rip);
    return encode_buffer_view_common(view_gpu_va, desc.buffer.num_elements, desc.format,
                                     desc.buffer.structure_byte_stride, desc.buffer.flags, desc.component_mapping, true,
                                     caller_rip);
}

HwBufferDescriptor encode_buffer_uav_descriptor(const D3D12UnorderedAccessViewDesc& desc, uint64_t view_gpu_va,
                                                uint64_t caller_rip) {
    if (desc.view_dimension != 1u)
        stop_hw_desc("buf_uav_dim", "encode_buffer_uav_descriptor called with non-buffer view_dimension",
                     desc.view_dimension, caller_rip);
    return encode_buffer_view_common(view_gpu_va, desc.buffer.num_elements, desc.format,
                                     desc.buffer.structure_byte_stride, desc.buffer.flags, 0u, false, caller_rip);
}

HwBufferDescriptor encode_address_buffer_srv(const D3D12XboxAddressViewDesc& desc, uint64_t view_gpu_va,
                                             uint64_t caller_rip) {
    D3D12ShaderResourceViewDesc srv{};
    std::memcpy(&srv, &desc, sizeof(srv));
    return encode_buffer_srv_descriptor(srv, view_gpu_va, caller_rip);
}

HwBufferDescriptor encode_address_buffer_uav(const D3D12XboxAddressViewDesc& desc, uint64_t view_gpu_va,
                                             uint64_t caller_rip) {
    D3D12UnorderedAccessViewDesc uav{};
    std::memcpy(&uav, &desc, sizeof(uav));
    return encode_buffer_uav_descriptor(uav, view_gpu_va, caller_rip);
}

HwBufferDescriptor encode_acceleration_structure_srv_descriptor(const D3D12ShaderResourceViewDesc& desc,
                                                                uint64_t slot_gpu_va, uint64_t caller_rip) {
    if (desc.view_dimension != 11u)
        stop_hw_desc("rtas_wrong_dim",
                     "encode_acceleration_structure_srv_descriptor called with non-RTAS view_dimension",
                     desc.view_dimension, caller_rip);
    if (desc.format != 0u)
        stop_hw_desc("rtas_nonzero_format", "acceleration-structure SRV requires DXGI_FORMAT_UNKNOWN (0)", desc.format,
                     caller_rip);
    if (slot_gpu_va == 0u)
        return HwBufferDescriptor{{0u, 0u, 0u, 0u}};
    if ((slot_gpu_va & (kTlasSlotAlignment - 1u)) != 0u)
        stop_hw_desc("rtas_misaligned_va", "acceleration-structure native slot GPU VA is not 8-byte aligned",
                     slot_gpu_va, caller_rip);
    if (!is_canonical_gpu_va48(slot_gpu_va))
        stop_hw_desc("rtas_noncanonical_va",
                     "acceleration-structure native slot GPU VA is not canonical in 48 bits (bits 63:47 must match)",
                     slot_gpu_va, caller_rip);

    // Words 0..1 carry the canonical 48-bit native TLAS slot BDA (word1[31:16] == 0, words 2..3 == 0);
    // translated shaders sign-extend bit 47 and load the 64-bit native AS address in O(1).
    HwBufferDescriptor out{};
    out.words[0] = static_cast<uint32_t>(slot_gpu_va & 0xFFFFFFFFu);
    out.words[1] = static_cast<uint32_t>((slot_gpu_va >> 32u) & 0xFFFFu);
    out.words[2] = 0u;
    out.words[3] = 0u;
    return out;
}

// ---------------------------------------------------------------- Image encoders

namespace {

HwImageDescriptor encode_image_common(const D3D12ResourceDesc& res_desc, uint32_t view_dxgi_format,
                                      uint32_t host_image_index, SqImgType sq_type, uint32_t dst_sel_12,
                                      uint32_t base_level, uint32_t last_level, uint32_t max_mip, uint32_t base_array,
                                      uint32_t depth_last_slice, bool is_uav3d, float min_lod_clamp,
                                      uint64_t caller_rip) {
    if (host_image_index >= kMaxHostImageIndex)
        stop_hw_desc("img_index_overflow", "host_image_index exceeds 23-bit binding contract limit (0x800000)",
                     host_image_index, caller_rip);
    if (host_image_index == 0)
        return HwImageDescriptor{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

    if (res_desc.width == 0 || res_desc.width > 16384u)
        stop_hw_desc("img_width_range", "image width out of GFX10.3 range (1..16384)", res_desc.width, caller_rip);
    const uint32_t effective_height = (res_desc.dimension == 2u) ? 1u : res_desc.height;
    if (effective_height == 0 || effective_height > 16384u)
        stop_hw_desc("img_height_range", "image height out of GFX10.3 range (1..16384)", effective_height, caller_rip);
    if (base_level > 15u || last_level > 15u || max_mip > 15u)
        stop_hw_desc("img_mip_range", "image mip level out of 4-bit GFX10.3 range", (base_level << 8u) | last_level,
                     caller_rip);
    if (base_array > 8191u || depth_last_slice > 8191u)
        stop_hw_desc("img_slice_range", "image array/depth slice out of 13-bit GFX10.3 range", depth_last_slice,
                     caller_rip);

    const uint32_t fmt_dxgi = (view_dxgi_format != 0) ? view_dxgi_format : res_desc.format;
    const HwFormatInfo& fmt = dxgi_to_gfx10_image_format(fmt_dxgi, caller_rip);

    const uint32_t w_m1 = static_cast<uint32_t>(res_desc.width - 1u);
    const uint32_t h_m1 = effective_height - 1u;
    const uint32_t min_lod_q = float_to_u4_8(min_lod_clamp);
    const uint32_t sw_mode = map_resource_sw_mode(res_desc, caller_rip);

    // SQ_IMG_RSRC_WORD0..7 (GFX10.3, Mesa gfx10-rsrc.json & ac_descriptors.c:521-562)
    // Contract override: word0 holds host_image_index (< 0x800000); word1[7:0] (BASE_ADDRESS_HI) = 0.
    HwImageDescriptor out{};
    out.words[0] = host_image_index;
    out.words[1] = ((min_lod_q & 0xFFFu) << 8u) | ((static_cast<uint32_t>(fmt.gfx10_format) & 0x1FFu) << 20u) |
                   ((w_m1 & 3u) << 30u);
    out.words[2] = ((w_m1 >> 2u) & 0xFFFu) | ((h_m1 & 0x3FFFu) << 14u) | (1u << 31u); // RESOURCE_LEVEL = 1
    out.words[3] = (dst_sel_12 & 0xFFFu) | ((base_level & 0xFu) << 12u) | ((last_level & 0xFu) << 16u) |
                   ((sw_mode & 0x1Fu) << 20u) | ((static_cast<uint32_t>(fmt.bc_swizzle) & 7u) << 25u) |
                   ((static_cast<uint32_t>(sq_type) & 0xFu) << 28u);
    out.words[4] = (depth_last_slice & 0x1FFFu) | ((base_array & 0x1FFFu) << 16u);
    // PERF_MOD = 4; bits 31:30: the native numeric class (native_binding_abi.h), which no console reader of word 5
    // uses.
    out.words[5] = (is_uav3d ? 1u : 0u) | ((max_mip & 0xFu) << 4u) | (4u << 20u) |
                   (uint32_t(fmt.numeric_class) << native_abi::kImgClassW5Shift);
    // Word 6 (zero in a console T#): the native image meta word, the logical extent the T# carries. A UAV replaces it
    // with its R64 view index (encode_image_uav_descriptor).
    // (Width and height were checked to 1..16384 above, so their 14-bit fields need no mask.)
    out.words[6] = native_abi::kImgMetaValid | fmt.numeric_class | (w_m1 << native_abi::kImgMetaWidthShift) |
                   (h_m1 << native_abi::kImgMetaHeightShift);
    out.words[7] = 0u;
    return out;
}

uint32_t resolve_resource_mip_levels(const D3D12ResourceDesc& res_desc) noexcept {
    if (res_desc.mip_levels != 0u)
        return res_desc.mip_levels;
    uint32_t max_dim =
        std::max(static_cast<uint32_t>(std::max<uint64_t>(1u, res_desc.width)), std::max(1u, res_desc.height));
    if (res_desc.dimension == 4u)
        max_dim = std::max(max_dim, std::max<uint32_t>(1u, res_desc.depth_or_array_size));
    uint32_t mips = 1u;
    while (max_dim > 1u) {
        max_dim >>= 1u;
        ++mips;
    }
    return mips;
}

} // namespace

HwImageDescriptor encode_image_srv_descriptor(const D3D12ResourceDesc& res_desc,
                                              const D3D12ShaderResourceViewDesc* view_desc, uint32_t host_image_index,
                                              uint64_t caller_rip) {
    if (host_image_index >= kMaxHostImageIndex)
        stop_hw_desc("img_index_overflow", "host_image_index exceeds 23-bit binding contract limit (0x800000)",
                     host_image_index, caller_rip);
    if (host_image_index == 0)
        return HwImageDescriptor{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

    const uint32_t res_mips = resolve_resource_mip_levels(res_desc);
    const uint32_t res_layers = (res_desc.depth_or_array_size == 0) ? 1u : res_desc.depth_or_array_size;
    const uint32_t samples = (res_desc.sample_desc.count == 0) ? 1u : res_desc.sample_desc.count;

    uint32_t dim = 0;
    uint32_t view_fmt = res_desc.format;
    uint32_t mapping = kD3d12DefaultShader4ComponentMapping;
    uint32_t u[6] = {};
    if (view_desc) {
        dim = view_desc->view_dimension;
        if (view_desc->format != 0)
            view_fmt = view_desc->format;
        mapping = view_desc->component_mapping;
        std::memcpy(u, &view_desc->tex, sizeof(u));
    } else {
        if (res_desc.dimension == 2u) {
            dim = (res_layers > 1u) ? 3u : 2u;
        } else if (res_desc.dimension == 3u) {
            if (samples > 1u)
                dim = (res_layers > 1u) ? 7u : 6u;
            else
                dim = (res_layers > 1u) ? 5u : 4u;
        } else if (res_desc.dimension == 4u) {
            dim = 8u;
        } else {
            stop_hw_desc("img_default_srv_dim", "unsupported D3D12ResourceDesc.dimension for default image SRV",
                         res_desc.dimension, caller_rip);
        }
        // Default whole-resource subresource fields
        if (dim == 7u) {
            u[0] = 0u;
            u[1] = res_layers;
        } else {
            u[0] = 0u;
            u[1] = res_mips;
            if (dim == 3u || dim == 5u) {
                u[2] = 0u;
                u[3] = res_layers;
            }
        }
    }

    const HwFormatInfo& fmt = dxgi_to_gfx10_image_format(view_fmt, caller_rip);
    const uint32_t dst_sel = compose_component_mapping(fmt.swizzle, mapping, caller_rip);

    auto resolve_mips = [&](uint32_t first_mip, uint32_t mip_count_in, uint32_t& out_last) {
        if (first_mip >= res_mips)
            stop_hw_desc("srv_mip_range", "SRV most_detailed_mip >= resource mip_levels", first_mip, caller_rip);
        const uint32_t count =
            (mip_count_in == 0xFFFFFFFFu || mip_count_in == 0u) ? (res_mips - first_mip) : mip_count_in;
        if (count > res_mips - first_mip)
            stop_hw_desc("srv_mip_range", "SRV mip range exceeds resource mip_levels", count, caller_rip);
        out_last = first_mip + count - 1u;
    };

    auto resolve_layers = [&](uint32_t first_slice, uint32_t slice_count_in, uint32_t& out_last) {
        if (first_slice >= res_layers)
            stop_hw_desc("srv_array_range", "SRV first_array_slice >= resource depth_or_array_size", first_slice,
                         caller_rip);
        const uint32_t count =
            (slice_count_in == 0xFFFFFFFFu || slice_count_in == 0u) ? (res_layers - first_slice) : slice_count_in;
        if (count > res_layers - first_slice)
            stop_hw_desc("srv_array_range", "SRV array range exceeds resource depth_or_array_size", count, caller_rip);
        out_last = first_slice + count - 1u;
    };

    SqImgType sq_type = kSqImg2D;
    uint32_t base_level = 0;
    uint32_t last_level = 0;
    uint32_t max_mip = res_mips - 1u;
    uint32_t base_array = 0;
    uint32_t depth_last = 0;
    const float min_lod = view_desc ? srv_min_lod_clamp(*view_desc) : 0.0f;

    // Exact D3D12_SHADER_RESOURCE_VIEW_DESC union layout at +0x10..+0x27 (u[0..5]):
    switch (dim) {
    case 2u: // TEX1D: {MostDetailedMip, MipLevels, ResourceMinLODClamp}
        sq_type = kSqImg1D;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        break;
    case 3u: // TEX1DARRAY: {MostDetailedMip, MipLevels, FirstArraySlice, ArraySize, ResourceMinLODClamp}
        sq_type = kSqImg1DArray;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        base_array = u[2];
        resolve_layers(u[2], u[3], depth_last);
        break;
    case 4u: // TEX2D: {MostDetailedMip, MipLevels, PlaneSlice, ResourceMinLODClamp}
        sq_type = kSqImg2D;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        break;
    case 5u: // TEX2DARRAY: {MostDetailedMip, MipLevels, FirstArraySlice, ArraySize, PlaneSlice, ResourceMinLODClamp}
        sq_type = kSqImg2DArray;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        base_array = u[2];
        resolve_layers(u[2], u[3], depth_last);
        break;
    case 6u: // TEX2DMS: {UnusedField}
        sq_type = kSqImg2DMsaa;
        base_level = 0;
        last_level = sample_count_log2(samples, caller_rip);
        max_mip = last_level;
        break;
    case 7u: // TEX2DMSARRAY: {FirstArraySlice, ArraySize}
        sq_type = kSqImg2DMsaaArray;
        base_level = 0;
        last_level = sample_count_log2(samples, caller_rip);
        max_mip = last_level;
        base_array = u[0];
        resolve_layers(u[0], u[1], depth_last);
        break;
    case 8u: // TEX3D: {MostDetailedMip, MipLevels, ResourceMinLODClamp}
        sq_type = kSqImg3D;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        base_array = 0;
        depth_last = res_layers - 1u;
        break;
    case 9u: // TEXCUBE: {MostDetailedMip, MipLevels, ResourceMinLODClamp}
        if (res_layers < 6u)
            stop_hw_desc("srv_cube_slices", "TEXCUBE SRV requires at least 6 array slices", res_layers, caller_rip);
        sq_type = kSqImgCube;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        base_array = 0;
        depth_last = 5u;
        break;
    case 10u: { // TEXCUBEARRAY: {MostDetailedMip, MipLevels, First2DArrayFace, NumCubes, ResourceMinLODClamp}
        sq_type = kSqImgCube;
        base_level = u[0];
        resolve_mips(u[0], u[1], last_level);
        base_array = u[2];
        const uint32_t faces = srv_cube_array_faces(base_array, u[3], res_layers);
        if (faces == 0u || (faces % 6u) != 0u)
            stop_hw_desc("srv_cubearray_faces", "TEXCUBEARRAY face count must be a non-zero multiple of 6", faces,
                         caller_rip);
        resolve_layers(base_array, faces, depth_last);
        break;
    }
    default:
        stop_hw_desc("img_srv_dim", "unhandled D3D12_SRV_DIMENSION for image descriptor", dim, caller_rip);
    }

    return encode_image_common(res_desc, view_fmt, host_image_index, sq_type, dst_sel, base_level, last_level, max_mip,
                               base_array, depth_last, false, min_lod, caller_rip);
}

HwImageDescriptor encode_image_uav_descriptor(const D3D12ResourceDesc& res_desc,
                                              const D3D12UnorderedAccessViewDesc* view_desc, const HwUavIndices& index,
                                              uint64_t caller_rip) {
    for (const uint32_t i : {index.sampled, index.storage, index.wide})
        if (i >= kMaxHostImageIndex)
            stop_hw_desc("uav_index_overflow", "UAV index exceeds 23-bit binding contract limit (0x800000)", i,
                         caller_rip);
    if ((index.sampled == 0) != (index.storage == 0))
        stop_hw_desc("uav_partial_index", "UAV with only one of its sampled and storage indices", index.sampled,
                     caller_rip);
    if (index.storage == 0)
        return HwImageDescriptor{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    const uint32_t host_image_index = index.sampled;

    const uint32_t res_mips = resolve_resource_mip_levels(res_desc);
    const uint32_t res_layers = (res_desc.depth_or_array_size == 0) ? 1u : res_desc.depth_or_array_size;

    uint32_t dim = 0;
    uint32_t view_fmt = res_desc.format;
    uint32_t mip_slice = 0;
    uint32_t first_slice = 0;
    uint32_t slice_count_in = 0xFFFFFFFFu;

    if (view_desc) {
        dim = view_desc->view_dimension;
        if (view_desc->format != 0)
            view_fmt = view_desc->format;
        mip_slice = view_desc->tex.mip_slice;
        first_slice = view_desc->tex.first_array_slice;
        slice_count_in = view_desc->tex.array_size;
    } else {
        if (res_desc.dimension == 2u)
            dim = (res_layers > 1u) ? 3u : 2u;
        else if (res_desc.dimension == 3u)
            dim = (res_layers > 1u) ? 5u : 4u;
        else if (res_desc.dimension == 4u)
            dim = 8u;
        else
            stop_hw_desc("img_default_uav_dim", "unsupported D3D12ResourceDesc.dimension for default image UAV",
                         res_desc.dimension, caller_rip);
    }

    if (mip_slice >= res_mips)
        stop_hw_desc("uav_mip_range", "UAV mip_slice >= resource mip_levels", mip_slice, caller_rip);

    const HwFormatInfo& fmt = dxgi_to_gfx10_image_format(view_fmt, caller_rip);
    const uint32_t dst_sel = pack_swizzle(fmt.swizzle);

    SqImgType sq_type = kSqImg2D;
    uint32_t base_array = 0;
    uint32_t depth_last = 0;
    bool is_uav3d = false;

    switch (dim) {
    case 2u: // TEX1D
        sq_type = kSqImg1D;
        break;
    case 3u: { // TEX1DARRAY
        sq_type = kSqImg1DArray;
        if (first_slice >= res_layers)
            stop_hw_desc("uav_array_range", "UAV first_array_slice >= resource depth_or_array_size", first_slice,
                         caller_rip);
        const uint32_t cnt =
            (slice_count_in == 0xFFFFFFFFu || slice_count_in == 0u) ? (res_layers - first_slice) : slice_count_in;
        if (cnt > res_layers - first_slice)
            stop_hw_desc("uav_array_range", "UAV array range exceeds resource depth_or_array_size", cnt, caller_rip);
        base_array = first_slice;
        depth_last = first_slice + cnt - 1u;
        break;
    }
    case 4u: // TEX2D
        sq_type = kSqImg2D;
        break;
    case 5u: { // TEX2DARRAY
        sq_type = kSqImg2DArray;
        if (first_slice >= res_layers)
            stop_hw_desc("uav_array_range", "UAV first_array_slice >= resource depth_or_array_size", first_slice,
                         caller_rip);
        const uint32_t cnt =
            (slice_count_in == 0xFFFFFFFFu || slice_count_in == 0u) ? (res_layers - first_slice) : slice_count_in;
        if (cnt > res_layers - first_slice)
            stop_hw_desc("uav_array_range", "UAV array range exceeds resource depth_or_array_size", cnt, caller_rip);
        base_array = first_slice;
        depth_last = first_slice + cnt - 1u;
        break;
    }
    case 8u: { // TEX3D: ARRAY_PITCH = 1, BASE_ARRAY = first_w, DEPTH = first_w + w_size - 1
        sq_type = kSqImg3D;
        is_uav3d = true;
        const uint32_t mip_depth = std::max(1u, res_layers >> mip_slice);
        if (first_slice >= mip_depth)
            stop_hw_desc("uav_w_slice_range", "3D UAV first_w_slice >= mip depth", first_slice, caller_rip);
        const uint32_t cnt =
            (slice_count_in == 0xFFFFFFFFu || slice_count_in == 0u) ? (mip_depth - first_slice) : slice_count_in;
        if (cnt > mip_depth - first_slice)
            stop_hw_desc("uav_w_slice_range", "3D UAV W slice range exceeds mip depth", cnt, caller_rip);
        base_array = first_slice;
        depth_last = first_slice + cnt - 1u;
        break;
    }
    default:
        stop_hw_desc("img_uav_dim", "unhandled D3D12_UAV_DIMENSION for image descriptor", dim, caller_rip);
    }

    HwImageDescriptor out =
        encode_image_common(res_desc, view_fmt, host_image_index, sq_type, dst_sel, mip_slice, mip_slice, res_mips - 1u,
                            base_array, depth_last, is_uav3d, 0.0f, caller_rip);
    if ((fmt.gfx10_format == kGfx10Fmt32_32Uint) != (index.wide != 0))
        stop_hw_desc("uav_64bit_format",
                     "UAV 64-bit view index given for a format other than 32_32_UINT, or missing for one",
                     fmt.gfx10_format, caller_rip);
    out.words[6] = index.wide;
    out.words[7] = index.storage;
    return out;
}

// ---------------------------------------------------------------- Sampler decoder & encoders

void decode_hw_sampler(const uint32_t words[4], DecodedSamplerState& out, uint64_t caller_rip) {
    const uint32_t w0 = words[0];
    const uint32_t w1 = words[1];
    const uint32_t w2 = words[2];
    const uint32_t w3 = words[3];

    // Check reserved/unhandled bits strictly (stop loudly rather than silently dropping hardware state).
    const uint32_t max_aniso = (w0 >> 9u) & 7u;
    if (max_aniso > 4u)
        stop_hw_desc("sampler_max_aniso_ratio", "SQ_IMG_SAMP_WORD0::MAX_ANISO_RATIO > 4 (16x)", w0, caller_rip);
    if ((w0 & (1u << 15u)) != 0u)
        stop_hw_desc("sampler_force_unnormalized", "SQ_IMG_SAMP_WORD0::FORCE_UNNORMALIZED is not supported", w0,
                     caller_rip);
    if ((w0 & (1u << 19u)) != 0u)
        stop_hw_desc("sampler_mc_coord_trunc", "SQ_IMG_SAMP_WORD0::MC_COORD_TRUNC is not supported", w0, caller_rip);
    if ((w0 & (1u << 20u)) != 0u)
        stop_hw_desc("sampler_force_degamma", "SQ_IMG_SAMP_WORD0::FORCE_DEGAMMA is not supported", w0, caller_rip);
    if ((w0 & (1u << 27u)) != 0u)
        stop_hw_desc("sampler_trunc_coord", "SQ_IMG_SAMP_WORD0::TRUNC_COORD is not supported", w0, caller_rip);
    const uint32_t filter_mode = (w0 >> 29u) & 3u;
    if (filter_mode == 3u)
        stop_hw_desc("sampler_filter_mode_reserved", "SQ_IMG_SAMP_WORD0::FILTER_MODE == 3 (reserved)", w0, caller_rip);
    if ((w0 & (1u << 31u)) != 0u)
        stop_hw_desc("sampler_skip_degamma", "SQ_IMG_SAMP_WORD0::SKIP_DEGAMMA is not supported", w0, caller_rip);

    if (((w2 >> 14u) & 0x3Fu) != 0u)
        stop_hw_desc("sampler_lod_bias_sec", "SQ_IMG_SAMP_WORD2::LOD_BIAS_SEC is non-zero", w2, caller_rip);
    const uint32_t z_filter = (w2 >> 24u) & 3u;
    if (z_filter == 3u)
        stop_hw_desc("sampler_z_filter_reserved", "SQ_IMG_SAMP_WORD2::Z_FILTER == 3 (reserved)", w2, caller_rip);
    if ((w2 & (1u << 30u)) != 0u)
        stop_hw_desc("sampler_blend_zero_prt", "SQ_IMG_SAMP_WORD2::BLEND_ZERO_PRT is not supported", w2, caller_rip);
    if ((w2 & (1u << 31u)) != 0u)
        stop_hw_desc("sampler_word2_reserved", "SQ_IMG_SAMP_WORD2 reserved bit 31 is set", w2, caller_rip);
    if ((w3 & 0x3FFFF000u) != 0u)
        stop_hw_desc("sampler_word3_reserved", "SQ_IMG_SAMP_WORD3 reserved bits [29:12] are non-zero", w3, caller_rip);

    out = DecodedSamplerState{};
    out.clamp_x = static_cast<uint8_t>(w0 & 7u);
    out.clamp_y = static_cast<uint8_t>((w0 >> 3u) & 7u);
    out.clamp_z = static_cast<uint8_t>((w0 >> 6u) & 7u);
    out.max_aniso_ratio = static_cast<uint8_t>(max_aniso);
    out.depth_compare_func = static_cast<uint8_t>((w0 >> 12u) & 7u);
    out.disable_cube_wrap = ((w0 >> 28u) & 1u) != 0u;
    out.filter_mode = static_cast<uint8_t>(filter_mode);
    // RDNA2 SQ_IMG_SAMP_WORD0 has no compare-enable bit: non-comparison samplers encode DEPTH_COMPARE_FUNC=NEVER (0),
    // and Vulkan forbids compareEnable=VK_TRUE on non-Dref fetches (poison) or MIN/MAX reduction samplers.
    out.compare_enable = (out.filter_mode == kSqFilterModeBlend && out.depth_compare_func != kSqCompareNever);

    out.min_lod_u4_8 = static_cast<uint16_t>(w1 & 0xFFFu);
    out.max_lod_u4_8 = static_cast<uint16_t>((w1 >> 12u) & 0xFFFu);
    out.min_lod = static_cast<float>(out.min_lod_u4_8) / 256.0f;
    out.max_lod = static_cast<float>(out.max_lod_u4_8) / 256.0f;

    // Sign-extend 14-bit signed 6.8 fixed point LOD_BIAS (w2[13:0]).
    int32_t lb = static_cast<int32_t>(w2 & 0x3FFFu);
    if (lb & 0x2000)
        lb -= 0x4000;
    out.lod_bias_s6_8 = static_cast<int16_t>(lb);
    out.mip_lod_bias = static_cast<float>(out.lod_bias_s6_8) / 256.0f;

    out.mag_filter = static_cast<uint8_t>((w2 >> 20u) & 3u);
    out.min_filter = static_cast<uint8_t>((w2 >> 22u) & 3u);
    out.z_filter = static_cast<uint8_t>(z_filter);
    out.mip_filter = static_cast<uint8_t>((w2 >> 26u) & 3u);
    out.mip_point_preclamp = ((w2 >> 28u) & 1u) != 0u;

    out.host_sampler_index = static_cast<uint16_t>(w3 & 0xFFFu);
    out.border_color_type = static_cast<uint8_t>((w3 >> 30u) & 3u);
}

void decoded_sampler_to_vk(const DecodedSamplerState& s, VkSamplerCreateInfo& out,
                           VkSamplerReductionModeCreateInfo* out_reduction, uint64_t caller_rip,
                           bool allow_non_seamless_cube) {
    auto map_clamp = [&](uint8_t c) -> VkSamplerAddressMode {
        switch (c) {
        case kSqClampWrap:
            return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case kSqClampMirror:
            return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case kSqClampLastTexel:
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case kSqClampMirrorOnceLastTexel:
            return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        case kSqClampBorder:
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default:
            stop_hw_desc("sampler_clamp_vk", "unhandled SQ_TEX_CLAMP mode for Vulkan sampler", c, caller_rip);
        }
    };

    auto map_xy = [&](uint8_t f) -> VkFilter {
        switch (f) {
        case kSqXyFilterPoint:
        case kSqXyFilterAnisoPoint:
            return VK_FILTER_NEAREST;
        case kSqXyFilterBilinear:
        case kSqXyFilterAnisoBilinear:
            return VK_FILTER_LINEAR;
        default:
            stop_hw_desc("sampler_xy_filter", "unhandled SQ_TEX_XY_FILTER", f, caller_rip);
        }
    };

    auto map_compare = [&](uint8_t cmp) -> VkCompareOp {
        switch (cmp) {
        case kSqCompareNever:
            return VK_COMPARE_OP_NEVER;
        case kSqCompareLess:
            return VK_COMPARE_OP_LESS;
        case kSqCompareEqual:
            return VK_COMPARE_OP_EQUAL;
        case kSqCompareLessEqual:
            return VK_COMPARE_OP_LESS_OR_EQUAL;
        case kSqCompareGreater:
            return VK_COMPARE_OP_GREATER;
        case kSqCompareNotEqual:
            return VK_COMPARE_OP_NOT_EQUAL;
        case kSqCompareGreaterEqual:
            return VK_COMPARE_OP_GREATER_OR_EQUAL;
        case kSqCompareAlways:
            return VK_COMPARE_OP_ALWAYS;
        default:
            stop_hw_desc("sampler_depth_compare", "unhandled SQ_TEX_DEPTH_COMPARE", cmp, caller_rip);
        }
    };

    out = VkSamplerCreateInfo{};
    out.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    out.pNext = nullptr;
    out.flags = (allow_non_seamless_cube && s.disable_cube_wrap) ? VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT : 0u;
    out.magFilter = map_xy(s.mag_filter);
    out.minFilter = map_xy(s.min_filter);
    out.mipmapMode =
        (s.mip_filter == kSqMipFilterLinear) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    out.addressModeU = map_clamp(s.clamp_x);
    out.addressModeV = map_clamp(s.clamp_y);
    out.addressModeW = map_clamp(s.clamp_z);
    out.mipLodBias = s.mip_lod_bias;

    // Anisotropic filtering is the XY filters' choice; MAX_ANISO_RATIO only bounds it (Mesa ac_build_sampler_descriptor
    // and radv_tex_filter pair the ratio with an ANISO_* filter; a bilinear filter with a ratio set filters bilinear).
    const bool aniso = (s.mag_filter >= kSqXyFilterAnisoPoint) || (s.min_filter >= kSqXyFilterAnisoPoint);
    out.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
    out.maxAnisotropy = aniso ? static_cast<float>(s.max_anisotropy()) : 1.0f;

    out.compareEnable = s.compare_enable ? VK_TRUE : VK_FALSE;
    out.compareOp = map_compare(s.depth_compare_func);
    if (s.mip_filter == kSqMipFilterNone) {
        // The base level only. maxLod 0 would also force the magnification filter (lambda clamped to 0); 0.25 keeps
        // minification and still rounds to the base level (Vulkan, Samplers: the emulation of GL_LINEAR/GL_NEAREST).
        out.minLod = 0.0f;
        out.maxLod = 0.25f;
    } else {
        out.minLod = s.min_lod;
        out.maxLod = s.max_lod;
    }

    switch (s.border_color_type) {
    case kSqBorderTransBlack:
        out.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        break;
    case kSqBorderOpaqueBlack:
        out.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        break;
    case kSqBorderOpaqueWhite:
        out.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        break;
    case kSqBorderRegister:
        out.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        break;
    default:
        stop_hw_desc("sampler_border_color", "unhandled SQ_TEX_BORDER_COLOR", s.border_color_type, caller_rip);
    }
    out.unnormalizedCoordinates = VK_FALSE;

    if (out_reduction) {
        *out_reduction = VkSamplerReductionModeCreateInfo{};
        out_reduction->sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        if (s.filter_mode == kSqFilterModeMin) {
            out_reduction->reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
            out.pNext = out_reduction;
        } else if (s.filter_mode == kSqFilterModeMax) {
            out_reduction->reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX;
            out.pNext = out_reduction;
        } else if (s.filter_mode == kSqFilterModeBlend) {
            out_reduction->reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
        } else {
            stop_hw_desc("sampler_filter_type", "unhandled SQ_IMG_FILTER_TYPE", s.filter_mode, caller_rip);
        }
    } else if (s.filter_mode != kSqFilterModeBlend) {
        // Still validate filter_mode even if caller omitted reduction struct.
        if (s.filter_mode != kSqFilterModeMin && s.filter_mode != kSqFilterModeMax)
            stop_hw_desc("sampler_filter_type", "unhandled SQ_IMG_FILTER_TYPE", s.filter_mode, caller_rip);
    }
}

HwSamplerDescriptor encode_hw_sampler(const DecodedSamplerState& s, uint32_t host_sampler_index, uint64_t caller_rip) {
    if (host_sampler_index >= kMaxHostSamplerIndex)
        stop_hw_desc("sampler_index_overflow", "host_sampler_index exceeds 12-bit binding contract limit (4096)",
                     host_sampler_index, caller_rip);
    if (s.max_aniso_ratio > 4u)
        stop_hw_desc("sampler_max_aniso_ratio", "sampler max_aniso_ratio > 4", s.max_aniso_ratio, caller_rip);
    if (s.filter_mode > 2u)
        stop_hw_desc("sampler_filter_mode", "sampler filter_mode > 2", s.filter_mode, caller_rip);
    if (s.z_filter > 2u)
        stop_hw_desc("sampler_z_filter", "sampler z_filter > 2", s.z_filter, caller_rip);
    if (s.min_lod_u4_8 > 4095u || s.max_lod_u4_8 > 4095u)
        stop_hw_desc("sampler_lod_range", "sampler u4.8 LOD out of range", s.max_lod_u4_8, caller_rip);
    if (s.lod_bias_s6_8 < -8192 || s.lod_bias_s6_8 > 8191)
        stop_hw_desc("sampler_lod_bias_range", "sampler s6.8 LOD bias out of range",
                     static_cast<uint64_t>(s.lod_bias_s6_8), caller_rip);

    HwSamplerDescriptor out{};
    out.words[0] = (static_cast<uint32_t>(s.clamp_x) & 7u) | ((static_cast<uint32_t>(s.clamp_y) & 7u) << 3u) |
                   ((static_cast<uint32_t>(s.clamp_z) & 7u) << 6u) |
                   ((static_cast<uint32_t>(s.max_aniso_ratio) & 7u) << 9u) |
                   ((static_cast<uint32_t>(s.depth_compare_func) & 7u) << 12u) |
                   (s.disable_cube_wrap ? (1u << 28u) : 0u) | ((static_cast<uint32_t>(s.filter_mode) & 3u) << 29u);
    out.words[1] =
        (static_cast<uint32_t>(s.min_lod_u4_8) & 0xFFFu) | ((static_cast<uint32_t>(s.max_lod_u4_8) & 0xFFFu) << 12u);
    out.words[2] =
        (static_cast<uint32_t>(s.lod_bias_s6_8) & 0x3FFFu) | ((static_cast<uint32_t>(s.mag_filter) & 3u) << 20u) |
        ((static_cast<uint32_t>(s.min_filter) & 3u) << 22u) | ((static_cast<uint32_t>(s.z_filter) & 3u) << 24u) |
        ((static_cast<uint32_t>(s.mip_filter) & 3u) << 26u) | (s.mip_point_preclamp ? (1u << 28u) : 0u);
    out.words[3] = (host_sampler_index & 0xFFFu) | ((static_cast<uint32_t>(s.border_color_type) & 3u) << 30u);
    return out;
}

HwSamplerDescriptor encode_static_sampler(const D3D12StaticSamplerDesc& desc, uint32_t host_sampler_index,
                                          uint64_t caller_rip) {
    // D3D12_FILTER bit layout:
    //   bit 0 (0x01): MIP linear
    //   bit 2 (0x04): MAG linear
    //   bit 4 (0x10): MIN linear
    //   bit 6 (0x40): ANISOTROPIC
    //   bits 8:7 (0x180): 0=STANDARD, 1=COMPARISON, 2=MINIMUM, 3=MAXIMUM
    if ((desc.filter & ~0x1D5u) != 0u)
        stop_hw_desc("static_sampler_filter", "unhandled D3D12_FILTER value in static sampler", desc.filter,
                     caller_rip);

    DecodedSamplerState s{};
    s.clamp_x = map_d3d12_address_mode(desc.address_u, caller_rip);
    s.clamp_y = map_d3d12_address_mode(desc.address_v, caller_rip);
    s.clamp_z = map_d3d12_address_mode(desc.address_w, caller_rip);

    const bool is_aniso = (desc.filter & 0x40u) != 0u;
    const uint32_t red_bits = (desc.filter >> 7u) & 3u;
    if (red_bits == 0u) {
        s.filter_mode = kSqFilterModeBlend;
        s.compare_enable = false;
        s.depth_compare_func = kSqCompareNever;
    } else if (red_bits == 1u) {
        s.filter_mode = kSqFilterModeBlend;
        s.compare_enable = true;
        s.depth_compare_func = map_d3d12_compare_func(desc.comparison_func, caller_rip);
    } else if (red_bits == 2u) {
        s.filter_mode = kSqFilterModeMin;
        s.compare_enable = false;
        s.depth_compare_func = kSqCompareNever;
    } else {
        s.filter_mode = kSqFilterModeMax;
        s.compare_enable = false;
        s.depth_compare_func = kSqCompareNever;
    }

    if (is_aniso) {
        s.max_aniso_ratio = map_d3d12_aniso_ratio(desc.max_anisotropy, caller_rip);
        s.mag_filter = (desc.filter & 0x04u) ? kSqXyFilterAnisoBilinear : kSqXyFilterAnisoPoint;
        s.min_filter = (desc.filter & 0x10u) ? kSqXyFilterAnisoBilinear : kSqXyFilterAnisoPoint;
    } else {
        s.max_aniso_ratio = 0u;
        s.mag_filter = (desc.filter & 0x04u) ? kSqXyFilterBilinear : kSqXyFilterPoint;
        s.min_filter = (desc.filter & 0x10u) ? kSqXyFilterBilinear : kSqXyFilterPoint;
    }
    s.z_filter = kSqZFilterNone;
    s.mip_filter = (desc.filter & 0x01u) ? kSqMipFilterLinear : kSqMipFilterPoint;
    s.mip_point_preclamp = true;

    s.min_lod_u4_8 = float_to_u4_8(desc.min_lod);
    s.max_lod_u4_8 = float_to_u4_8(desc.max_lod);
    s.lod_bias_s6_8 = float_to_s6_8(desc.mip_lod_bias);
    s.min_lod = static_cast<float>(s.min_lod_u4_8) / 256.0f;
    s.max_lod = static_cast<float>(s.max_lod_u4_8) / 256.0f;
    s.mip_lod_bias = static_cast<float>(s.lod_bias_s6_8) / 256.0f;

    if (desc.border_color > 2u)
        stop_hw_desc("static_sampler_border", "unhandled D3D12_STATIC_BORDER_COLOR", desc.border_color, caller_rip);
    s.border_color_type = static_cast<uint8_t>(desc.border_color);

    return encode_hw_sampler(s, host_sampler_index, caller_rip);
}

CustomBorderColorKey make_custom_border_color_key(const float rgba[4]) noexcept {
    CustomBorderColorKey key{};
    for (int i = 0; i < 4; ++i) {
        const float v = (rgba[i] == 0.0f) ? 0.0f : rgba[i]; // Normalize -0.0f -> +0.0f
        std::memcpy(&key.rgba_bits[i], &v, sizeof(v));
    }
    return key;
}

void VkSamplerHeapData::attach_registered_border_index(uint32_t border_color_index) noexcept {
    custom_border_index.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_INDEX_CREATE_INFO_EXT;
    custom_border_index.index = border_color_index;
    const void* tail = nullptr;
    if (has_reduction) {
        reduction.pNext = nullptr;
        tail = &reduction;
    }
    if (has_custom_border) {
        custom_border.pNext = tail;
        tail = &custom_border;
    }
    custom_border_index.pNext = tail;
    info.pNext = &custom_border_index;
}

void decode_xbox_sampler_61(const D3D12XboxSamplerDesc& desc, DecodedSamplerState& out, uint64_t caller_rip) {
    // Verified against 0x1412b96b0 (gfxSamplerState_ExpandDesc):
    //   filter_words[0] (+0x04): MAG (1=LINEAR, 2=POINT, 3=ANISO)
    //   filter_words[1] (+0x08): MIN (1=LINEAR, 2=POINT, 3=ANISO)
    //   filter_words[2] (+0x0c): MIP (0=NONE, 1=POINT, 2=LINEAR)
    //   filter_words[3] (+0x10): Z   (0=NONE, 1=POINT, 2=LINEAR)
    //   filter_words[4] (+0x14): reduction (0=BLEND, 1=MIN, 2=MAX)
    auto map_xy_slot61 = [&](uint32_t w) -> uint8_t {
        switch (w) {
        case 1u:
            return kSqXyFilterBilinear;
        case 2u:
            return kSqXyFilterPoint;
        case 3u:
            return kSqXyFilterAnisoBilinear;
        default:
            stop_hw_desc("slot61_filter_xy", "unhandled slot 61 filter_words[0/1] value", w, caller_rip);
        }
    };

    out = DecodedSamplerState{};
    out.mag_filter = map_xy_slot61(desc.filter_words[0]);
    out.min_filter = map_xy_slot61(desc.filter_words[1]);
    if (desc.filter_words[2] > 2u)
        stop_hw_desc("slot61_filter_mip", "unhandled slot 61 mip filter_words[2]", desc.filter_words[2], caller_rip);
    out.mip_filter = static_cast<uint8_t>(desc.filter_words[2]);
    if (desc.filter_words[3] > 2u)
        stop_hw_desc("slot61_filter_z", "unhandled slot 61 z filter_words[3]", desc.filter_words[3], caller_rip);
    out.z_filter = kSqZFilterNone;
    if (desc.filter_words[4] > 2u)
        stop_hw_desc("slot61_filter_reduction", "unhandled slot 61 reduction filter_words[4]", desc.filter_words[4],
                     caller_rip);
    out.filter_mode = static_cast<uint8_t>(desc.filter_words[4]);

    const bool is_aniso = (desc.filter_words[0] == 3u) || (desc.filter_words[1] == 3u);
    out.max_aniso_ratio = is_aniso ? map_d3d12_aniso_ratio(desc.max_anisotropy, caller_rip) : 0u;

    out.clamp_x = map_d3d12_address_mode(desc.address_u, caller_rip);
    out.clamp_y = map_d3d12_address_mode(desc.address_v, caller_rip);
    out.clamp_z = map_d3d12_address_mode(desc.address_w, caller_rip);

    out.depth_compare_func = map_d3d12_compare_func(desc.comparison_func, caller_rip);
    // D3D12XBOX_SAMPLER_DESC has no comparison-filter flag: gfxSamplerState_ExpandDesc (0x1412b97ad..0x1412b97c3)
    // writes comparison_func=1 (NEVER) for all non-comparison samplers, and tests bit 7 (0x80) which is also set for
    // MAXIMUM (0x180). Gate compare_enable on BLEND reduction + non-NEVER so normal and MIN/MAX samplers keep
    // compareEnable=VK_FALSE (Vulkan forbids compareEnable=VK_TRUE on non-Dref fetches or MIN/MAX reduction).
    out.compare_enable = (out.filter_mode == kSqFilterModeBlend && desc.comparison_func != 0u &&
                          out.depth_compare_func != kSqCompareNever);

    out.min_lod_u4_8 = float_to_u4_8(desc.min_lod);
    out.max_lod_u4_8 = float_to_u4_8(desc.max_lod);
    out.lod_bias_s6_8 = float_to_s6_8(desc.mip_lod_bias);
    out.min_lod = static_cast<float>(out.min_lod_u4_8) / 256.0f;
    out.max_lod = static_cast<float>(out.max_lod_u4_8) / 256.0f;
    out.mip_lod_bias = static_cast<float>(out.lod_bias_s6_8) / 256.0f;
    out.mip_point_preclamp = true;

    const float* bc = desc.border_color;
    for (int i = 0; i < 4; ++i) {
        if (std::isnan(bc[i]))
            stop_hw_desc("sampler_nan_border", "slot 61 sampler border_color contains NaN", static_cast<uint64_t>(i),
                         caller_rip);
    }
    if (bc[0] == 0.0f && bc[1] == 0.0f && bc[2] == 0.0f && bc[3] == 0.0f) {
        out.border_color_type = kSqBorderTransBlack;
        out.has_custom_border_color = false;
    } else if (bc[0] == 0.0f && bc[1] == 0.0f && bc[2] == 0.0f && bc[3] == 1.0f) {
        out.border_color_type = kSqBorderOpaqueBlack;
        out.has_custom_border_color = false;
    } else if (bc[0] == 1.0f && bc[1] == 1.0f && bc[2] == 1.0f && bc[3] == 1.0f) {
        out.border_color_type = kSqBorderOpaqueWhite;
        out.has_custom_border_color = false;
    } else {
        out.border_color_type = kSqBorderRegister;
        out.has_custom_border_color = true;
        for (int i = 0; i < 4; ++i)
            out.custom_border_color[i] = (bc[i] == 0.0f) ? 0.0f : bc[i];
    }
}

void decoded_sampler_to_vk_heap(const DecodedSamplerState& s, VkSamplerHeapData& out, uint64_t caller_rip,
                                bool allow_non_seamless_cube) {
    decoded_sampler_to_vk(s, out.info, &out.reduction, caller_rip, allow_non_seamless_cube);
    out.has_reduction = (s.filter_mode == kSqFilterModeMin || s.filter_mode == kSqFilterModeMax);
    if (s.border_color_type == kSqBorderRegister) {
        if (!s.has_custom_border_color) {
            stop_hw_desc("sampler_register_without_rgba",
                         "sampler requests BORDER_COLOR_TYPE=REGISTER without RGBA border color (decode from slot 61)",
                         s.border_color_type, caller_rip);
        }
        out.has_custom_border = true;
        out.custom_border = VkSamplerCustomBorderColorCreateInfoEXT{};
        out.custom_border.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
        for (int i = 0; i < 4; ++i)
            out.custom_border.customBorderColor.float32[i] =
                (s.custom_border_color[i] == 0.0f) ? 0.0f : s.custom_border_color[i];
        out.custom_border.format = VK_FORMAT_UNDEFINED;
        out.custom_border_key = make_custom_border_color_key(s.custom_border_color);
        out.custom_border_index = VkSamplerCustomBorderColorIndexCreateInfoEXT{};
        out.custom_border_index.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_INDEX_CREATE_INFO_EXT;
    } else {
        out.has_custom_border = false;
        out.custom_border_key = CustomBorderColorKey{};
    }
}

HwSamplerDescriptor encode_xbox_sampler_61(const D3D12XboxSamplerDesc& desc, uint32_t host_sampler_index,
                                           bool* out_has_custom_border, uint64_t caller_rip) {
    DecodedSamplerState s{};
    decode_xbox_sampler_61(desc, s, caller_rip);
    if (out_has_custom_border)
        *out_has_custom_border = s.has_custom_border_color;
    return encode_hw_sampler(s, host_sampler_index, caller_rip);
}

} // namespace host::gfx
