#pragma once

#include <array>
#include <cstdint>
#include <cstring>

#include <vulkan/vulkan.h>

#include "gfx/desc/root_signature.h"
#include "gfx/gfx_abi.h"
#include "gfx/native_binding_abi.h"

namespace host::gfx {

// ---------------------------------------------------------------- GFX10.3 / RDNA2 hardware descriptor constants
// Verified against Mesa src/amd/registers/gfx10-rsrc.json & gfx9.json (Q46) and real Xbox Series X
// shader descriptors (Q22, Q41, translator.md §5.3).

// Binding-contract limits (translator.md §5.3):
//   - Buffers carry their final canonical 48-bit GPU VA (top 17 bits equal: low-half NVIDIA or upper-half RADV such as
//     0xffff8001_00020000; shaders sign-extend bit 47) in word0 + word1[15:0].
//   - Acceleration structures (SRV dim 11) carry the canonical 48-bit GPU VA of their 8-byte native TLAS address slot
//     in word0 + word1[15:0], with word1[31:16] = 0 and words 2..3 = 0 (zero guest key, zero < 2^40 VA ceiling).
//   - Images carry their host VkImageView table index in word0 (< 2^23; 0 = null view), with word1[7:0] = 0.
//   - Samplers carry their host VkSampler table index in word3[11:0] (< 4096).
inline constexpr uint64_t kAccelStructAlignment = 256u;
inline constexpr uint64_t kTlasSlotAlignment = 8u;
inline constexpr uint32_t kMaxHostImageIndex = 0x800000u;
inline constexpr uint32_t kMaxHostSamplerIndex = 4096u;
inline constexpr uint32_t kD3d12DefaultShader4ComponentMapping = 0x1688u;

// True iff bits 63:47 are all zero or all one (canonical 48-bit address for bit-47 sign-extension).
inline constexpr bool is_canonical_gpu_va48(uint64_t va) noexcept {
    const uint64_t top17 = va >> 47u;
    return top17 == 0u || top17 == 0x1FFFFu;
}

// SQ_SEL_XYZW01 (Mesa gfx9.json / gfx10-rsrc.json)
enum SqSel : uint8_t {
    kSqSel0 = 0,
    kSqSel1 = 1,
    kSqSelX = 4,
    kSqSelY = 5,
    kSqSelZ = 6,
    kSqSelW = 7,
};

// SQ_IMG_RSRC_WORD3__BC_SWIZZLE (Mesa gfx10-rsrc.json)
enum SqBcSwizzle : uint8_t {
    kSqBcSwizzleXYZW = 0,
    kSqBcSwizzleXWYZ = 1,
    kSqBcSwizzleWZYX = 2,
    kSqBcSwizzleWXYZ = 3,
    kSqBcSwizzleZYXW = 4,
    kSqBcSwizzleYXWZ = 5,
};

// SQ_BUF_RSRC_WORD3__OOB_SELECT (Mesa gfx10-rsrc.json)
enum SqBufOobSelect : uint8_t {
    kSqOobStructuredWithOffset = 0,
    kSqOobStructured = 1,
    kSqOobDisabled = 2,
    kSqOobRaw = 3,
};

// SQ_RSRC_IMG_TYPE (Mesa gfx9.json / gfx10-rsrc.json)
enum SqImgType : uint8_t {
    kSqImg1D = 8,
    kSqImg2D = 9,
    kSqImg3D = 10,
    kSqImgCube = 11,
    kSqImg1DArray = 12,
    kSqImg2DArray = 13,
    kSqImg2DMsaa = 14,
    kSqImg2DMsaaArray = 15,
};

// SQ_TEX_CLAMP (Mesa gfx9.json)
enum SqTexClamp : uint8_t {
    kSqClampWrap = 0,
    kSqClampMirror = 1,
    kSqClampLastTexel = 2,
    kSqClampMirrorOnceLastTexel = 3,
    kSqClampHalfBorder = 4,
    kSqClampMirrorOnceHalfBorder = 5,
    kSqClampBorder = 6,
    kSqClampMirrorOnceBorder = 7,
};

// SQ_TEX_DEPTH_COMPARE (Mesa gfx9.json)
enum SqTexDepthCompare : uint8_t {
    kSqCompareNever = 0,
    kSqCompareLess = 1,
    kSqCompareEqual = 2,
    kSqCompareLessEqual = 3,
    kSqCompareGreater = 4,
    kSqCompareNotEqual = 5,
    kSqCompareGreaterEqual = 6,
    kSqCompareAlways = 7,
};

// SQ_IMG_FILTER_TYPE (SQ_IMG_SAMP_WORD0::FILTER_MODE)
enum SqFilterMode : uint8_t {
    kSqFilterModeBlend = 0,
    kSqFilterModeMin = 1,
    kSqFilterModeMax = 2,
};

// SQ_TEX_XY_FILTER
enum SqTexXyFilter : uint8_t {
    kSqXyFilterPoint = 0,
    kSqXyFilterBilinear = 1,
    kSqXyFilterAnisoPoint = 2,
    kSqXyFilterAnisoBilinear = 3,
};

// SQ_TEX_Z_FILTER
enum SqTexZFilter : uint8_t {
    kSqZFilterNone = 0,
    kSqZFilterPoint = 1,
    kSqZFilterLinear = 2,
};

// SQ_TEX_MIP_FILTER
enum SqTexMipFilter : uint8_t {
    kSqMipFilterNone = 0,
    kSqMipFilterPoint = 1,
    kSqMipFilterLinear = 2,
    kSqMipFilterPointAnisoAdj = 3,
};

// SQ_TEX_BORDER_COLOR
enum SqTexBorderColor : uint8_t {
    kSqBorderTransBlack = 0,
    kSqBorderOpaqueBlack = 1,
    kSqBorderOpaqueWhite = 2,
    kSqBorderRegister = 3,
};

// ---------------------------------------------------------------- DXGI -> GFX10.3 format table (pure data)

struct HwFormatInfo {
    uint32_t dxgi_format;      // DXGI_FORMAT numeric value
    uint16_t gfx10_format;     // GFX10_FORMAT_* enum value (Mesa gfx10-rsrc.json)
    uint8_t swizzle[4];        // Default SQ_SEL_* for (R, G, B, A)
    uint8_t bc_swizzle;        // SqBcSwizzle (SQ_IMG_RSRC_WORD3::BC_SWIZZLE)
    uint8_t bytes_per_element; // Element size (or block size for BC*) in bytes
    uint8_t block_dim;         // 1 for uncompressed, 4 for BC*
    bool buffers_ok;           // Valid in SQ_BUF_RSRC_WORD3::FORMAT (7-bit field, non-BC/SRGB/depth)
    bool images_ok;            // Valid in SQ_IMG_RSRC_WORD1::FORMAT (excludes R32G32B32_* buffers-only)
    bool is_srgb;
    bool is_depth;
    bool is_stencil;
    uint8_t numeric_class; // native_abi::gfx10_format_numeric_class(gfx10_format), filled by the table (not listed)
};

// Pure lookup into the static table; returns nullptr for unknown/unsupported DXGI formats.
const HwFormatInfo* lookup_dxgi_hw_format(uint32_t dxgi_format) noexcept;

// Strict lookups that stop loudly on unknown DXGI formats or invalid usage (e.g. BC/SRGB on buffer,
// R32G32B32_* on image).
const HwFormatInfo& dxgi_to_gfx10_buffer_format(uint32_t dxgi_format, uint64_t caller_rip = 0);
const HwFormatInfo& dxgi_to_gfx10_image_format(uint32_t dxgi_format, uint64_t caller_rip = 0);

// Returns the full static format table for external-oracle validation.
const HwFormatInfo* dxgi_hw_format_table(size_t* out_count) noexcept;

// ---------------------------------------------------------------- Hardware descriptor payloads

// GFX10.3 V# buffer descriptor (16 bytes, SQ_BUF_RSRC_WORD0..3).
struct HwBufferDescriptor {
    uint32_t words[4];
};
static_assert(sizeof(HwBufferDescriptor) == 16);

// GFX10.3 T# image descriptor (32 bytes, SQ_IMG_RSRC_WORD0..7).
struct HwImageDescriptor {
    uint32_t words[8];
};
static_assert(sizeof(HwImageDescriptor) == 32);

// GFX10.3 S# sampler descriptor (16 bytes, SQ_IMG_SAMP_WORD0..3).
struct HwSamplerDescriptor {
    uint32_t words[4];
};
static_assert(sizeof(HwSamplerDescriptor) == 16);

// 32-byte CBV/SRV/UAV descriptor heap slot (buffer descriptors occupy words[0..3]; words[4..7] are 0 on a console
// slot or the native words, native_binding_abi.h).
struct HwDescriptorSlot {
    uint32_t words[8];
};
static_assert(sizeof(HwDescriptorSlot) == 32);

inline HwDescriptorSlot pack_buffer_descriptor_slot(const HwBufferDescriptor& buf) noexcept {
    return HwDescriptorSlot{{buf.words[0], buf.words[1], buf.words[2], buf.words[3], 0u, 0u, 0u, 0u}};
}

// A buffer-shaped slot of the native binding ABI: the console V# in words 0..3 and the native words in 4..7
// (native_binding_abi.h). With `n.tag == 0` this is pack_buffer_descriptor_slot.
inline HwDescriptorSlot pack_native_buffer_slot(const HwBufferDescriptor& buf,
                                                const native_abi::NativeSlotWords& n) noexcept {
    return HwDescriptorSlot{
        {buf.words[0], buf.words[1], buf.words[2], buf.words[3], n.heap_index, n.aux, n.bytes, n.tag}};
}

inline HwDescriptorSlot pack_image_descriptor_slot(const HwImageDescriptor& img) noexcept {
    return HwDescriptorSlot{{img.words[0], img.words[1], img.words[2], img.words[3], img.words[4], img.words[5],
                             img.words[6], img.words[7]}};
}

// ---------------------------------------------------------------- Buffer descriptor encoders (CBV / SRV / UAV)

// Computes the byte offset `first_element * element_stride` for a D3D12 buffer SRV/UAV, validating the
// combination of (format, structure_byte_stride, flags) and stopping loudly on invalid combinations.
uint64_t buffer_view_byte_offset(uint64_t first_element, uint32_t dxgi_format, uint32_t structure_byte_stride,
                                 uint32_t flags, uint64_t caller_rip = 0);

// Cold error helper for inline descriptor encoders.
[[noreturn]] void stop_hw_desc_noncanonical_cbv(uint64_t view_gpu_va, uint64_t caller_rip);

// Encodes a CBV into GFX10.3 SQ_BUF_RSRC_WORD0..3. `view_gpu_va` is the final canonical 48-bit GPU VA resolved
// through the GPU memory seam (0 produces a null descriptor; non-canonical top 17 bits stop loudly).
// Matches the console's native inline CBV descriptor (all 6 switched sites in q21-gpu-address-paths.md, e.g.
// 0x144da8f03-0x144da8f23): STRIDE = 16, NUM_RECORDS = ceil(size / 16), OOB_SELECT = 0 (structured with offset).
// Dynamic-indexed cbuffer loads (e.g. VBatchText / VBatchVertexCxformEAlpha `buffer_load_dwordx4 ..., idxen`)
// multiply vindex by STRIDE; s_buffer_load_dword* uses NUM_RECORDS * STRIDE as the byte limit.
inline HwBufferDescriptor encode_cbv_descriptor(const D3D12ConstantBufferViewDesc& desc, uint64_t view_gpu_va,
                                                uint64_t caller_rip = 0) {
    if (!is_canonical_gpu_va48(view_gpu_va))
        stop_hw_desc_noncanonical_cbv(view_gpu_va, caller_rip);
    if (view_gpu_va == 0 || desc.size_in_bytes == 0)
        return HwBufferDescriptor{{0u, 0u, 0u, 0u}};
    // GFX10_FORMAT_32_FLOAT (22), XYZW swizzle, RESOURCE_LEVEL = 1, OOB_SELECT = kSqOobStructuredWithOffset (0).
    constexpr uint32_t kCbvWord3 = (static_cast<uint32_t>(kSqSelX) | (static_cast<uint32_t>(kSqSelY) << 3u) |
                                    (static_cast<uint32_t>(kSqSelZ) << 6u) | (static_cast<uint32_t>(kSqSelW) << 9u)) |
                                   (22u << 12u) | (1u << 24u) |
                                   (static_cast<uint32_t>(kSqOobStructuredWithOffset) << 28u);
    HwBufferDescriptor out{};
    out.words[0] = static_cast<uint32_t>(view_gpu_va);
    out.words[1] = static_cast<uint32_t>((view_gpu_va >> 32u) & 0xFFFFu) | (16u << 16u);
    out.words[2] = static_cast<uint32_t>((static_cast<uint64_t>(desc.size_in_bytes) + 15u) >> 4u);
    out.words[3] = kCbvWord3;
    return out;
}

// Encodes a D3D12 buffer SRV (raw, structured, or typed) into GFX10.3 SQ_BUF_RSRC_WORD0..3.
// `view_gpu_va` is the final canonical 48-bit GPU VA of element `desc.buffer.first_element` (already offset and
// resolved by the caller; 0 produces a null descriptor; non-canonical top 17 bits stop loudly).
HwBufferDescriptor encode_buffer_srv_descriptor(const D3D12ShaderResourceViewDesc& desc, uint64_t view_gpu_va,
                                                uint64_t caller_rip = 0);

// Encodes a D3D12 buffer UAV (raw, structured, or typed) into GFX10.3 SQ_BUF_RSRC_WORD0..3.
// `view_gpu_va` is the final 48-bit GPU VA of element `desc.buffer.first_element`.
HwBufferDescriptor encode_buffer_uav_descriptor(const D3D12UnorderedAccessViewDesc& desc, uint64_t view_gpu_va,
                                                uint64_t caller_rip = 0);

// Convenience wrappers for Device slots 70/71 (`D3D12XboxAddressViewDesc`) when `view_dimension == 1` (BUFFER).
HwBufferDescriptor encode_address_buffer_srv(const D3D12XboxAddressViewDesc& desc, uint64_t view_gpu_va,
                                             uint64_t caller_rip = 0);
HwBufferDescriptor encode_address_buffer_uav(const D3D12XboxAddressViewDesc& desc, uint64_t view_gpu_va,
                                             uint64_t caller_rip = 0);

// Encodes a D3D12 ray-tracing acceleration-structure SRV (`view_dimension == 11`, `format == 0`) into 16 bytes
// (placed in a 32-byte slot via `pack_buffer_descriptor_slot`). `slot_gpu_va` is the canonical 48-bit Vulkan device
// address of the 8-byte GPU-ordered native TLAS address slot owned by `RtManager` (0 produces a null descriptor;
// misaligned or non-canonical 48-bit addresses stop loudly; zero < 2^40 VA ceiling).
HwBufferDescriptor encode_acceleration_structure_srv_descriptor(const D3D12ShaderResourceViewDesc& desc,
                                                                uint64_t slot_gpu_va, uint64_t caller_rip = 0);

// ---------------------------------------------------------------- Image descriptor encoders (SRV / UAV)

// D3D12's ResourceMinLODClamp of a texture SRV, from the word its dimension keeps it in (D3D12_TEX*_SRV); 0 for a
// dimension without one. One reading for the T# (encode_image_srv_descriptor) and the host's view (srv_key).
inline float srv_min_lod_clamp(const D3D12ShaderResourceViewDesc& v) noexcept {
    uint32_t u[6];
    std::memcpy(u, &v.tex, sizeof u);
    uint32_t k = 0;
    switch (v.view_dimension) {
    case 2: // TEX1D {MostDetailedMip, MipLevels, ResourceMinLODClamp}
    case 8: // TEX3D, the same
    case 9: // TEXCUBE, the same
        k = 2;
        break;
    case 3:  // TEX1DARRAY {.., FirstArraySlice, ArraySize, ResourceMinLODClamp}
    case 10: // TEXCUBEARRAY {.., First2DArrayFace, NumCubes, ResourceMinLODClamp}
        k = 4;
        break;
    case 4: // TEX2D {.., PlaneSlice, ResourceMinLODClamp}
        k = 3;
        break;
    case 5: // TEX2DARRAY {.., FirstArraySlice, ArraySize, PlaneSlice, ResourceMinLODClamp}
        k = 5;
        break;
    default:
        return 0.0f;
    }
    float f;
    std::memcpy(&f, &u[k], sizeof f);
    return f;
}

// The array layers (faces) a TEXCUBEARRAY SRV covers: NumCubes * 6, or every layer from First2DArrayFace for a
// NumCubes of 0 or -1. One rule for the T# (encode_image_srv_descriptor) and the host's view (d3d12_xs.cpp's srv_key),
// so that the image type the translated program picks from the T# (a cube array past six faces, spv_image.cpp) is
// the view's type.
inline uint32_t srv_cube_array_faces(uint32_t first_face, uint32_t num_cubes, uint32_t layers) noexcept {
    if (num_cubes == 0xFFFFFFFFu || num_cubes == 0u)
        return first_face < layers ? layers - first_face : 0u;
    return num_cubes * 6u;
}

// Encodes a D3D12 texture SRV into GFX10.3 SQ_IMG_RSRC_WORD0..7 with `host_image_index` placed in word0
// (< 0x800000; 0 produces a null descriptor) and word1[7:0] = 0. All metadata fields read by console
// shaders (WIDTH_LO/HI, HEIGHT, FORMAT, MIN_LOD, DST_SEL, BASE_LEVEL, LAST_LEVEL, SW_MODE, BC_SWIZZLE,
// TYPE, DEPTH, BASE_ARRAY, ARRAY_PITCH, MAX_MIP) match GFX10.3 hardware layout.
// Passing `view_desc == nullptr` encodes a whole-resource default SRV.
HwImageDescriptor encode_image_srv_descriptor(const D3D12ResourceDesc& res_desc,
                                              const D3D12ShaderResourceViewDesc* view_desc, uint32_t host_image_index,
                                              uint64_t caller_rip = 0);

// The host indices of one UAV's view (design 5.3): the same view sampled (word 0: loads that do not know their slot's
// kind fetch through it) and as storage (word 7: stores, atomics, storage reads), and for a 32_32_UINT view the
// R64_UINT storage view of the same image (word 6: 64-bit atomics), zero otherwise. All zero: the null UAV.
struct HwUavIndices {
    uint32_t sampled = 0, storage = 0, wide = 0;
};

// Encodes a D3D12 texture UAV into GFX10.3 SQ_IMG_RSRC_WORD0..7 (setting ARRAY_PITCH = 1 for 3D UAVs), its view's
// indices in words 0, 7 and 6. Passing `view_desc == nullptr` encodes a mip-0 whole-slice default UAV.
HwImageDescriptor encode_image_uav_descriptor(const D3D12ResourceDesc& res_desc,
                                              const D3D12UnorderedAccessViewDesc* view_desc, const HwUavIndices& index,
                                              uint64_t caller_rip = 0);

// ---------------------------------------------------------------- Sampler state decoder & encoders

// Canonical bit-exact key for custom border colors (-0.0f normalized to +0.0f) so the sampler heap can
// deduplicate `vkRegisterCustomBorderColorEXT` registrations cleanly.
struct CustomBorderColorKey {
    uint32_t rgba_bits[4] = {0u, 0u, 0u, 0u};
    bool operator==(const CustomBorderColorKey&) const = default;
    auto operator<=>(const CustomBorderColorKey&) const = default;
};

CustomBorderColorKey make_custom_border_color_key(const float rgba[4]) noexcept;

struct DecodedSamplerState {
    uint8_t clamp_x = kSqClampWrap;
    uint8_t clamp_y = kSqClampWrap;
    uint8_t clamp_z = kSqClampWrap;
    uint8_t max_aniso_ratio = 0; // 0..4 -> 1x, 2x, 4x, 8x, 16x
    uint8_t depth_compare_func = kSqCompareNever;
    bool compare_enable = false;
    uint8_t filter_mode = kSqFilterModeBlend;
    uint8_t mag_filter = kSqXyFilterPoint;
    uint8_t min_filter = kSqXyFilterPoint;
    uint8_t z_filter = kSqZFilterNone;
    uint8_t mip_filter = kSqMipFilterPoint;
    uint8_t border_color_type = kSqBorderTransBlack;
    bool disable_cube_wrap = false;
    bool mip_point_preclamp = true; // Console hardware sets word2[28] = 1 in all 174,428 Q41 literals
    uint16_t min_lod_u4_8 = 0;      // Raw u4.8 fixed point (0..4095)
    uint16_t max_lod_u4_8 = 0x0c00; // Raw u4.8 fixed point (0..4095; 0x0c00 = 12.0)
    int16_t lod_bias_s6_8 = 0;      // Raw signed 6.8 fixed point (-8192..8191)
    float min_lod = 0.0f;
    float max_lod = 12.0f;
    float mip_lod_bias = 0.0f;
    uint16_t host_sampler_index = 0; // word3[11:0] (0..4095)
    bool has_custom_border_color = false;
    float custom_border_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t max_anisotropy() const noexcept { return 1u << max_aniso_ratio; }
};

// Pure-data Vulkan 1.4 sampler creation payload ready for `VK_EXT_descriptor_heap`
// (`vkRegisterCustomBorderColorEXT` + `vkWriteSamplerDescriptorsEXT`). No Vulkan runtime calls.
// Graphics-layer registration sequence for Device slot 61 samplers:
//   1. Enable `VK_EXT_custom_border_color` (`customBorderColors = VK_TRUE`,
//      `customBorderColorWithoutFormat = VK_TRUE`) and resolve `vkRegisterCustomBorderColorEXT`.
//   2. Decode with `decode_xbox_sampler_61(*desc, st, rip)`, encode with `encode_hw_sampler(st, 0, rip)`,
//      and deduplicate by `hw_sampler_full_dedup_key(unindexed, st)`.
//   3. On miss, call `decoded_sampler_to_vk_heap(st, data, rip)`. When `data.has_custom_border` is true,
//      deduplicate by `data.custom_border_key`, register once via
//      `vkRegisterCustomBorderColorEXT(device, &data.custom_border, VK_FALSE, &border_idx)`,
//      then call `data.attach_registered_border_index(border_idx)`.
//   4. Pass `&data.info` to `vkWriteSamplerDescriptorsEXT` (pNext carries both reduction & custom border index).
struct VkSamplerHeapData {
    VkSamplerCreateInfo info{};
    VkSamplerReductionModeCreateInfo reduction{};
    VkSamplerCustomBorderColorCreateInfoEXT custom_border{};
    VkSamplerCustomBorderColorIndexCreateInfoEXT custom_border_index{};
    bool has_reduction = false;
    bool has_custom_border = false;
    CustomBorderColorKey custom_border_key{};

    // Chains `custom_border_index` (with `border_color_index`) and `custom_border` (when `has_custom_border` is true)
    // onto `info.pNext`, preserving `reduction` in the pNext chain when `has_reduction` is true. Safe to call
    // repeatedly.
    void attach_registered_border_index(uint32_t border_color_index) noexcept;
};

// Decodes 4 GFX10.3 SQ_IMG_SAMP_WORD0..3 dwords (from a shader literal or sampler heap) into typed state.
// Stops loudly on reserved/unhandled bits or invalid enum encodings.
void decode_hw_sampler(const uint32_t words[4], DecodedSamplerState& out, uint64_t caller_rip = 0);

// Decodes a Device slot 61 (`CreateSamplerX`, 0x6c bytes built at 0x1412b96b0) sampler into typed state,
// preserving the float RGBA custom border color when it is not one of the 3 built-in border colors.
void decode_xbox_sampler_61(const D3D12XboxSamplerDesc& desc, DecodedSamplerState& out, uint64_t caller_rip = 0);

// Translates decoded GFX10.3 sampler state into pure Vulkan 1.4 VkSamplerCreateInfo data (no Vulkan calls).
// When `out_reduction != nullptr` and `s.filter_mode != kSqFilterModeBlend`, populates `*out_reduction`
// and chains it onto `out.pNext`.
void decoded_sampler_to_vk(const DecodedSamplerState& s, VkSamplerCreateInfo& out,
                           VkSamplerReductionModeCreateInfo* out_reduction = nullptr, uint64_t caller_rip = 0,
                           bool allow_non_seamless_cube = false);

// Translates decoded sampler state into a self-contained `VkSamplerHeapData` bundle carrying
// `VkSamplerCustomBorderColorCreateInfoEXT` (`format = VK_FORMAT_UNDEFINED`, float32 RGBA) when
// `border_color_type == kSqBorderRegister`. Stops loudly if `border_color_type == kSqBorderRegister`
// without a populated custom border color.
void decoded_sampler_to_vk_heap(const DecodedSamplerState& s, VkSamplerHeapData& out, uint64_t caller_rip = 0,
                                bool allow_non_seamless_cube = false);

// Encodes decoded sampler state back to 4 GFX10.3 SQ_IMG_SAMP_WORD0..3 dwords with `host_sampler_index`
// placed in word3[11:0] (checked < 4096). Round-trips console literal samplers bit-for-bit when indexed 0.
HwSamplerDescriptor encode_hw_sampler(const DecodedSamplerState& s, uint32_t host_sampler_index,
                                      uint64_t caller_rip = 0);

// Encodes a D3D12 static sampler (root signature PRIV/RTS0) into 4 GFX10.3 S# words with `host_sampler_index`.
HwSamplerDescriptor encode_static_sampler(const D3D12StaticSamplerDesc& desc, uint32_t host_sampler_index,
                                          uint64_t caller_rip = 0);

// Encodes a Device slot 61 (`CreateSamplerX`, 0x6c bytes built at 0x1412b96b0) sampler into 4 GFX10.3 S# words.
// Sets `*out_has_custom_border = true` when `desc.border_color` is not one of the 3 built-in border colors.
HwSamplerDescriptor encode_xbox_sampler_61(const D3D12XboxSamplerDesc& desc, uint32_t host_sampler_index,
                                           bool* out_has_custom_border = nullptr, uint64_t caller_rip = 0);

// Canonical 4-dword deduplication key (strips word3[11:0] host sampler index; suitable when no custom border).
inline std::array<uint32_t, 4> hw_sampler_dedup_key(const HwSamplerDescriptor& s) noexcept {
    return {s.words[0], s.words[1], s.words[2], s.words[3] & ~0xFFFu};
}

// Complete sampler-heap deduplication key: distinguishes samplers with identical 4-dword S# words
// (`BORDER_COLOR_TYPE == 3`) that carry different custom border RGBA colors.
struct HwSamplerDedupKey {
    std::array<uint32_t, 4> words = {0u, 0u, 0u, 0u};
    bool has_custom_border = false;
    CustomBorderColorKey custom_border{};
    bool operator==(const HwSamplerDedupKey&) const = default;
    auto operator<=>(const HwSamplerDedupKey&) const = default;
};

inline HwSamplerDedupKey hw_sampler_full_dedup_key(const HwSamplerDescriptor& s,
                                                   const DecodedSamplerState& state) noexcept {
    HwSamplerDedupKey k{};
    k.words = hw_sampler_dedup_key(s);
    k.has_custom_border = state.has_custom_border_color;
    if (state.has_custom_border_color)
        k.custom_border = make_custom_border_color_key(state.custom_border_color);
    return k;
}

} // namespace host::gfx
