#pragma once

// The seam where pipeline creation asks for a program's translation (the translator, host/gfx/translator, plugs in
// here; tests register SPIR-V for a program hash). What a translation hands the layer is the settled contract's
// description (translator design 5.10), of which the layer uses:
//
//   - the SPIR-V, written against the fixed binding table (descriptor_heap.h) and the push data of root_args.h
//     (bytes 0-63, the parameter block) and dispatch.h (bytes 64-79, the dispatch block);
//   - the launch layout: what the parameter block's arguments are for this program. `RootRegisters`: the root
//     arguments packed as the game's programs expect them in registers (q41). `RootTableAddress`: the builder's form
//     (design 5.11): argument dwords 0-1 hold the 64-bit address of a root table in memory (below 2^40), which the
//     shell puts in s[0:1]; the layer writes the table. The form is the program's, not its signature's: the game
//     serializes its own programs' PRIV signatures to RTS0 as well (gfxRootSignature_UnpackSerialize 0x1455ac630),
//     so the layer takes the form from the bound pipeline at each dispatch (RootBinder::set_launch_form);
//   - whether the program reads the dispatch's thread counts. They are not part of the translation: they change per
//     dispatch, so the layer pushes them in the dispatch block (bytes 64-75; zero when the dispatch counts groups)
//     for every launch layout, and the shell switches off lanes past them. A thread-count dispatch of a program
//     that does not read them is refused (its lanes past the count would run);
//   - the console's group shape (thread-count dispatches are covered by it, not by the declared workgroup);
//   - whether full subgroups are required, and a required subgroup size (0: any; on this card only 32 exists);
//   - its group-shared bytes, including any emulation scratch (refused above the stage's limit: 48 KiB for compute);
//   - the root-signature key it was translated for (0: not stated; the builder's programs state none), matched on
//     the layout id and the heap flags;
//   - specialisation constants. Literal samplers come back from the translator as their four console words; the
//     provider maps them to the layer's sampler indices with TranslationContext::sampler_index (one index per
//     distinct state, shared with device slot 61) and passes the index as a specialisation constant.

#include "gfx/native_binding_abi.h"
#include "gfx/native_buffer_abi.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace host::gfx {

enum class LaunchLayout : uint8_t { RootRegisters, RootTableAddress };

// The stage a program runs as (the translator's Description::stage).
enum class ProgramStage : uint8_t { Compute, Vertex, Pixel, Geometry, Hull, Domain, Amplification, Mesh };

// A signature element (ISG1 / OSG1) as the translation states it (translator design 5.10; xlat::Element): semantic,
// index, the console register, the components present and the Vulkan location the translation gave it. A vertex
// program's inputs are at location `reg` (design 5.4): the layer places the input layout's element of the same
// semantic and index there.
struct StageElement {
    std::string semantic;
    uint32_t semantic_index = 0;
    uint32_t reg = 0;
    uint32_t mask = 0;          // components present (bit per x, y, z, w)
    uint8_t component_type = 0; // 1 uint32, 2 sint32, 3 float32 (as the signature encodes it)
    uint32_t location = 0;
};

// Stage linking: a set of user interface words, location L (0..31, the translator's fixed table) component C at bit
// 4L + C (mirroring xlat::InterfaceWords). A pixel translation states the words it loads (ProgramTranslation::
// input_words); a vertex or mesh translation given that set (TranslationFacts::live_outputs) writes no other.
struct InterfaceWords {
    uint64_t bits[2] = {};
    bool contains(const InterfaceWords& o) const noexcept {
        return (o.bits[0] & ~bits[0]) == 0 && (o.bits[1] & ~bits[1]) == 0;
    }
    InterfaceWords operator|(const InterfaceWords& o) const noexcept {
        return {{bits[0] | o.bits[0], bits[1] | o.bits[1]}};
    }
    bool operator==(const InterfaceWords&) const = default;
};

// Stage 6C: profile-guided direct-root image-class specialization facts and slot recipes (mirroring
// xlat::RootImageClassFact and xlat::ImageClassSlotRecipe without pulling translator headers into host_gfx).
inline constexpr uint8_t kImageClassFloat = 1u << 0;
inline constexpr uint8_t kImageClassSint = 1u << 1;
inline constexpr uint8_t kImageClassUint = 1u << 2;
inline constexpr uint8_t kImageClassAll = kImageClassFloat | kImageClassSint | kImageClassUint;
inline constexpr uint16_t kImageClassAnyRootDword = 0xffffu;
inline constexpr uint8_t kImageClassSpecRuleVersion = 1u;

inline constexpr uint8_t kImageClassSlotSampled = 1u << 0;
inline constexpr uint8_t kImageClassSlotStorageRead = 1u << 1;
inline constexpr uint8_t kImageClassSlotStorageWrite = 1u << 2;
inline constexpr uint8_t kImageClassSlotAtomic = 1u << 3;
inline constexpr uint8_t kImageClassSlotDynamicClass = 1u << 4;

// GFX10.3 T# word 1 (bits 28:20) numeric image-class mask (matches translator/src/emit.h):
// kImageClassFloat (1), kImageClassSint (2), or kImageClassUint (4).
inline uint8_t gfx10_word1_image_class_mask(uint32_t word1) noexcept {
    return uint8_t(1u << native_abi::gfx10_format_numeric_class(word1 >> 20));
}

struct ImageClassFact {
    uint8_t root_table = 0;                        // direct-root descriptor table index (0..2)
    uint16_t word1_byte_offset = 0;                // byte offset of T# word 1 inside that root table (4 mod 32)
    uint8_t class_mask = 0;                        // non-empty subset of kImageClassAll
    uint16_t root_dword = kImageClassAnyRootDword; // unique root-argument dword origin, or kImageClassAnyRootDword
    bool operator==(const ImageClassFact&) const = default;
    bool operator<(const ImageClassFact& o) const noexcept {
        if (root_table != o.root_table)
            return root_table < o.root_table;
        if (word1_byte_offset != o.word1_byte_offset)
            return word1_byte_offset < o.word1_byte_offset;
        if (root_dword != o.root_dword)
            return root_dword < o.root_dword;
        return class_mask < o.class_mask;
    }
};

struct ImageClassSlotDesc {
    ProgramStage stage = ProgramStage::Compute;
    uint8_t root_table = 0;
    uint16_t root_dword_origin = kImageClassAnyRootDword;
    uint16_t word1_byte_offset = 0;
    uint8_t access_flags = 0;
    uint8_t applied_class_mask = 0;
    bool unique_origin = false;
    uint8_t rule_version = kImageClassSpecRuleVersion;
    bool operator==(const ImageClassSlotDesc&) const = default;
};

// Stage 2A-2: direct-root V# buffer and T# image metadata specialization facts and slot recipes (mirroring
// xlat::RootBufferMetaFact / BufferMetaSlotRecipe / RootImageMetaFact / ImageMetaSlotRecipe).
inline constexpr uint8_t kBufMetaStride = 1u << 0;
inline constexpr uint8_t kBufMetaOobMode = 1u << 1;
inline constexpr uint8_t kBufMetaFormat = 1u << 2;
inline constexpr uint8_t kBufMetaScalarExtent = 1u << 3;
inline constexpr uint8_t kBufMetaBaseAlign = 1u << 4;
inline constexpr uint8_t kBufMetaAll =
    kBufMetaStride | kBufMetaOobMode | kBufMetaFormat | kBufMetaScalarExtent | kBufMetaBaseAlign;
inline constexpr uint8_t kBufferMetaSpecRuleVersion = 1u;
inline constexpr uint64_t kMaxBufferScalarExtent = 0xffffffffull * 0x3fffull;

inline constexpr uint8_t kImgMetaCubeArray = 1u << 0;
inline constexpr uint8_t kImgMetaDescType = 1u << 1;
inline constexpr uint8_t kImgMetaAll = kImgMetaCubeArray | kImgMetaDescType;
inline constexpr uint8_t kImageMetaSpecRuleVersion = 1u;

// GFX10.3 V# / T# metadata decoding helpers shared by record-time witness capture and submit-time revalidation.
inline uint8_t gfx10_buf_base_align(uint32_t w0) noexcept {
    return (w0 & 15u) == 0u ? 16u : (w0 & 7u) == 0u ? 8u : (w0 & 3u) == 0u ? 4u : 0u;
}
inline uint16_t gfx10_buf_stride(uint32_t w1) noexcept {
    return uint16_t((w1 >> 16) & 0x3fffu);
}
inline uint8_t gfx10_buf_oob_mode(uint32_t w3) noexcept {
    return uint8_t((w3 >> 28) & 3u);
}
inline uint8_t gfx10_buf_format(uint32_t w3) noexcept {
    return uint8_t((w3 >> 12) & 0x7fu);
}
inline uint64_t gfx10_buf_scalar_extent(uint32_t w1, uint32_t w2) noexcept {
    const uint64_t stride = gfx10_buf_stride(w1);
    return stride ? uint64_t(w2) * stride : uint64_t(w2);
}
inline bool gfx10_buf_scalar_extent_valid(uint32_t w0, uint32_t w1, uint32_t w2, uint64_t req_end) noexcept {
    if (req_end == 0ull || req_end > kMaxBufferScalarExtent)
        return false;
    const uint64_t base48 = uint64_t(w0) | (uint64_t(w1 & 0xffffu) << 32);
    constexpr uint64_t kMask48 = (1ull << 48) - 1ull;
    if (base48 == 0ull || base48 > kMask48 - req_end)
        return false;
    // Reject ranges crossing the 47-bit canonical sign-extension boundary.
    if (((base48 ^ (base48 + req_end - 1ull)) >> 47) != 0ull)
        return false;
    return gfx10_buf_scalar_extent(w1, w2) >= req_end;
}
inline bool gfx10_img_is_cube_array(uint32_t w4) noexcept {
    return (w4 & 0x1fffu) > (((w4 >> 16) & 0x1fffu) + 5u);
}
inline uint8_t gfx10_img_desc_type(uint32_t w3) noexcept {
    return uint8_t((w3 >> 28) & 0xfu);
}

struct BufferMetaFact {
    static constexpr uint16_t kAnyRootDword = kImageClassAnyRootDword;
    uint8_t root_table = 0;
    uint8_t field_mask = 0;
    uint16_t byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    uint16_t stride = 0;
    uint8_t oob_mode = 0;
    uint8_t format = 0;
    uint8_t base_align = 0;
    uint64_t scalar_extent_min = 0;
    bool operator==(const BufferMetaFact&) const = default;
    bool operator<(const BufferMetaFact& o) const noexcept {
        if (root_table != o.root_table)
            return root_table < o.root_table;
        if (byte_offset != o.byte_offset)
            return byte_offset < o.byte_offset;
        if (root_dword != o.root_dword)
            return root_dword < o.root_dword;
        if (field_mask != o.field_mask)
            return field_mask < o.field_mask;
        if (stride != o.stride)
            return stride < o.stride;
        if (oob_mode != o.oob_mode)
            return oob_mode < o.oob_mode;
        if (format != o.format)
            return format < o.format;
        if (base_align != o.base_align)
            return base_align < o.base_align;
        return scalar_extent_min < o.scalar_extent_min;
    }
};

struct BufferMetaSlotDesc {
    ProgramStage stage = ProgramStage::Compute;
    uint8_t root_table = 0;
    uint8_t used_fields_mask = 0;
    uint8_t applied_fields_mask = 0;
    uint16_t root_dword_origin = kImageClassAnyRootDword;
    uint16_t byte_offset = 0;
    uint16_t use_count = 0;
    uint8_t required_base_align = 0;
    bool unique_origin = false;
    uint8_t rule_version = kBufferMetaSpecRuleVersion;
    uint64_t max_scalar_end_byte = 0;
    bool operator==(const BufferMetaSlotDesc&) const = default;
};

struct ImageMetaFact {
    uint8_t root_table = 0;
    uint8_t field_mask = 0;
    uint16_t byte_offset = 0;
    uint16_t root_dword = kImageClassAnyRootDword;
    bool is_cube_array = false;
    uint8_t desc_type = 0;
    bool operator==(const ImageMetaFact&) const = default;
    bool operator<(const ImageMetaFact& o) const noexcept {
        if (root_table != o.root_table)
            return root_table < o.root_table;
        if (byte_offset != o.byte_offset)
            return byte_offset < o.byte_offset;
        if (root_dword != o.root_dword)
            return root_dword < o.root_dword;
        if (field_mask != o.field_mask)
            return field_mask < o.field_mask;
        if (is_cube_array != o.is_cube_array)
            return is_cube_array < o.is_cube_array;
        return desc_type < o.desc_type;
    }
};

struct ImageMetaSlotDesc {
    ProgramStage stage = ProgramStage::Compute;
    uint8_t root_table = 0;
    uint8_t used_fields_mask = 0;
    uint8_t applied_fields_mask = 0;
    uint16_t root_dword_origin = kImageClassAnyRootDword;
    uint16_t byte_offset = 0;
    uint16_t use_count = 0;
    bool applied_is_cube_array = false;
    uint8_t applied_desc_type = 0;
    bool unique_origin = false;
    uint8_t rule_version = kImageMetaSpecRuleVersion;
    bool operator==(const ImageMetaSlotDesc&) const = default;
};

// Phase 2.2 Tier-1: unconditional root-constant (UserData) known-bits specialization fact (mirroring
// xlat::UserDataConstFact without pulling translator headers into host_gfx). Only applies to ArgKind::constant
// root dwords P[root_dword] (never descriptor table, view, or heap pointers).
inline constexpr uint32_t kConstSpecRuleVersion = 1u;
inline constexpr uint32_t kMaxUserDataConstRootDword = 64u;

struct UserDataConstFact {
    uint32_t root_dword = 0;  // index k in P[0..param_dwords) (console SGPR s[arg_base + root_dword])
    uint32_t known_mask = 0;  // 0 = no-op; ~0u = exact 32-bit constant
    uint32_t known_value = 0; // canonicalized with known_value &= known_mask
    bool operator==(const UserDataConstFact&) const = default;
    bool operator<(const UserDataConstFact& o) const noexcept {
        if (root_dword != o.root_dword)
            return root_dword < o.root_dword;
        if (known_mask != o.known_mask)
            return known_mask < o.known_mask;
        return known_value < o.known_value;
    }
};

struct PgoStageRecipe {
    std::vector<ImageClassSlotDesc> image_class_slots;
    std::vector<BufferMetaSlotDesc> buffer_meta_slots;
    std::vector<ImageMetaSlotDesc> image_meta_slots;
    bool empty() const noexcept {
        return image_class_slots.empty() && buffer_meta_slots.empty() && image_meta_slots.empty();
    }
    bool operator==(const PgoStageRecipe&) const = default;
};

struct PgoSpecFacts {
    std::vector<ImageClassFact> image_classes;
    std::vector<BufferMetaFact> buffer_meta;
    std::vector<ImageMetaFact> image_meta;
    std::vector<UserDataConstFact> user_data_consts;
    bool empty() const noexcept {
        return image_classes.empty() && buffer_meta.empty() && image_meta.empty() && user_data_consts.empty();
    }
    bool operator==(const PgoSpecFacts&) const = default;
};

// Direct-root CBV -> Uniform Buffer slot metadata mirrored from xlat::CbvUboSlot without pulling translator headers
// into host_gfx. `is_fragment` selects the fragment half (slots 16..31, addressOffset 128..248) of the indirect
// device-address table pushed at offset 152 so pre-raster and pixel stages never collide on binding_slot 0..15.
struct CbvUboSlotDesc {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // set 2 binding = kCbvUboBaseBinding + binding_slot
    uint16_t byte_offset = 0;
    uint16_t root_dword_origin = kAnyRootDword;
    uint32_t declared_bytes = 0; // <= kCbvUboMaxBytes (65536), multiple of 16
    bool has_dynamic_offset = false;
    bool is_fragment = false;
    bool operator==(const CbvUboSlotDesc&) const = default;
};

// Direct-root Buffer -> StorageBuffer (SSBO) slot metadata mirrored from xlat::BufSsboSlot without pulling
// translator headers into host_gfx. `is_fragment` selects the fragment half (slots 24..47, addressOffset 96..188)
// of the indirect heap-index table pushed at offset 160 so pre-raster and pixel stages never collide on 0..23.
struct BufSsboSlotDesc {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // set 2 binding = kBufSsboBaseBinding + binding_slot
    uint16_t byte_offset = 0;
    uint16_t root_dword_origin = kAnyRootDword;
    bool writable = false;
    bool requires_stride_align4 = false;
    bool is_fragment = false;
    DirectSsboBounds bounds;
    bool operator==(const BufSsboSlotDesc&) const = default;
};

// Combined direct-root promoted buffer slots (CBV-UBO + BUF-SSBO) owned by one pipeline variant.
struct DirectBufferSlots {
    std::vector<CbvUboSlotDesc> cbv_ubo;
    std::vector<BufSsboSlotDesc> buf_ssbo;
    bool empty() const noexcept { return cbv_ubo.empty() && buf_ssbo.empty(); }
    bool operator==(const DirectBufferSlots&) const = default;
};

struct ProgramTranslation {
    std::vector<uint32_t> spirv;
    // When the provider has no translation: why (the translator's refusal, or what the device lacks), for the layer's
    // loud stop.
    std::string refusal;
    LaunchLayout launch = LaunchLayout::RootRegisters;
    bool reads_thread_counts = false;
    uint32_t console_group[3] = {1, 1, 1};
    uint32_t wave_groups = 1; // compute: workgroups launched per console group along x (translator Description)
    bool full_subgroups = false;
    uint32_t split_record_words = 0; // xlat Description::split_record_words (mesh_split translations)
    uint32_t required_subgroup_size = 0;
    uint32_t shared_bytes = 0;
    // Emitted convergent with subgroup-uniform control flow (translator Description::extensions): the device must
    // have VK_KHR_shader_subgroup_uniform_control_flow, else the pipeline is refused.
    bool needs_uniform_control_flow = false;
    // Uses a 64-bit image atomic (685 of the game's programs: image_atomic_umax): the device must have
    // shaderImageInt64Atomics, else the pipeline is refused.
    bool needs_image_int64_atomics = false;
    uint32_t root_key = 0;
    std::vector<std::pair<uint32_t, uint32_t>> specialisation; // (constant id, 32-bit value)
    // Raw S# words for relocating literal samplers in a captured graphics pipeline.
    std::vector<std::pair<uint32_t, std::array<uint32_t, 4>>> literal_sampler_words;
    // Graphics (device slot 86). The layer refuses a translation of another stage than the slot it was named in.
    ProgramStage stage = ProgramStage::Compute;
    std::vector<StageElement> inputs, outputs;
    uint8_t clip_distances = 0, cull_distances = 0;
    // Pixel: every user interface word the translation loads (the linked vertex or mesh stage's live outputs).
    InterfaceWords input_words;
    // Pixel: the un-overridden translator's input words (equals input_words unless a shader override replaced the
    // stage). Used by prebuild replay to match stock-pruned PR keys in gpl_used_pruned.bin superseded by an override.
    InterfaceWords stock_input_words;
    bool has_stock_input_words = false;
    // A vertex program's rect-list geometry stage (design 5.8: generated per vertex-output signature, one enlarged
    // triangle cut back by two clip distances), handed back when the context asks for it: a pipeline of topology
    // type 0x13 needs it, and its absence is a refusal.
    std::vector<uint32_t> rect_stage;
    // A mesh program (design 5.9, 5.10): the workgroup it declares and the most vertices and primitives one group
    // outputs. The layer refuses one past the device's mesh limits (mesh_limits_refusal).
    uint32_t workgroup[3] = {1, 1, 1};
    uint32_t mesh_max_vertices = 0, mesh_max_primitives = 0;
    // The id the translation writes into the range table's fault ring (range_table.h: a range fault or a loop trip);
    // find_translation remembers which program it names (program_for_id). 0: none.
    uint32_t program_id = 0;
    // Phase 2B direct-table buffer slots to stage into set 2 binding 10 (NativeBufferWitnessTable).
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    // Stage 6C + Stage 2A-2 canonical direct-root descriptor-metadata slot recipes for guarded runtime specialization.
    std::vector<ImageClassSlotDesc> image_class_slots;
    std::vector<BufferMetaSlotDesc> buffer_meta_slots;
    std::vector<ImageMetaSlotDesc> image_meta_slots;
    // Opt-in direct-root CBV -> Uniform Buffer slots promoted to set 2 bindings 11..26 (empty unless auto_cbv_ubo).
    std::vector<CbvUboSlotDesc> cbv_ubo_slots;
    // Memory-access safety flags mirrored from xlat::Description for closed-world compute barrier deferral.
    bool has_global_store = false;
    bool all_addresses_from_descriptors = false;
    // Software-BVH fallback bitmask mirrored from xlat::Description::sw_bvh_fallback_mask():
    //   bit 0: live Op::BvhIntersect lowered via spv_bvh.cpp
    //   bit 1: surviving guest TLAS+0x30 header load on a rewritten RT site
    uint8_t sw_bvh_fallback = 0;
    // Opt-in direct-root Buffer -> StorageBuffer slots promoted to set 2 bindings 27..50 (empty unless auto_buf_ssbo).
    std::vector<BufSsboSlotDesc> buf_ssbo_slots;
    // The SPIR-V is a lifted override whose `.desc` says `abi native-v1` (native_binding_abi.h): its pipeline maps
    // set 3, takes root views as heap indices and has no direct CBV/SSBO slots.
    bool native_abi = false;
};

// What a translation depends on besides the program's bytes, as values: compared whole, so a provider that keeps
// translations keys them on all of it (app/src/translation.cpp). A fact that changes a translation goes here.
struct alignas(8) TranslationFacts {
    // The stage the pipeline description names the program in (slot 62: compute; slot 86: its subobject).
    ProgramStage stage = ProgramStage::Compute;
    // FSSM payload for two-payload vertex containers (0 = export stage with GS, 1 = plain vertex stage without GS;
    // ignored on single-payload containers).
    uint32_t payload = 0;
    // Slot 86 with topology type 0x13: hand back the vertex program's rect-list stage too.
    bool rect_list_stage = false;
    // Measured at start-up (VkDeviceContext::flushes_denormals): the device flushes f32 denormals as the console does,
    // so a translation need not flush them itself (translator design, section 6, rule 2).
    bool device_flushes_denormals = false;
    // Measured at start-up (VkDeviceContext::contracts_const_mul): the device's compiler fuses a multiply by a
    // power-of-two constant with an add in spite of NoContraction.
    bool device_contracts_const_mul = false;
    // Measured at start-up (VkDeviceContext::f2i_saturates): OpConvertFToU / OpConvertFToS saturate out-of-range
    // inputs and map NaN -> 0 bit-for-bit like RDNA2 v_cvt_u32_f32 / v_cvt_i32_f32.
    bool device_f2i_saturates = false;
    // Measured at start-up (VkDeviceContext::log2_edges_exact): GLSL Log2 returns -inf on +/-0/+/-denorm, NaN on
    // negative/NaN, and +inf on +inf.
    bool device_log2_edges_exact = false;
    // Measured at start-up (VkDeviceContext::pack_half_rtz): GLSL PackHalf2x16 rounds toward zero (RADV).
    bool device_pack_half_rtz = false;
    // Measured at start-up (VkDeviceContext::shift_add_carry_wrong): a scalar add's carry is wrong when an operand is a
    // shift by 1 to 4 (ACO's s_lshlN_add_u32 fold).
    bool device_shift_add_carry_wrong = false;
    // Measured at start-up (VkDeviceContext::minmax_orders_zero): GLSL NMin/NMax orders -0/-denorm below +0/+denorm.
    bool minmax_orders_zero = false;
    // The device was created with VK_KHR_shader_fma's shaderFmaFloat32: a fused multiply-add rounds once there.
    bool device_fma = false;
    // The device was created with shaderFloat16 and shaderInt16: half conversions use native OpFConvert.
    bool device_float16 = false;
    // The device satisfies xlat::supports_native_float16_arith() (shaderFloat16, shaderInt16, and
    // VkPhysicalDeviceVulkan12Properties::shaderSignedZeroInfNanPreserveFloat16; Vulkan VUID 06293).
    bool device_float16_szinp = false;
    // VkPhysicalDeviceDescriptorIndexingProperties::quadDivergentImplicitLod: true keeps native implicit LOD on
    // intra-quad divergent pixel descriptors (RTX 5080); false computes explicit quad gradients (RADV, llvmpipe).
    bool device_quad_divergent_implicit_lod = false;
    // VkDeviceContext::subgroup_32_stages: the stages (bit 0 compute, 1 pixel, 2 mesh) whose translations ask for a
    // 32-lane subgroup because the driver's default is wider (RADV); zero on NVIDIA.
    uint8_t device_subgroup_32_stages = 0;
    // VkDeviceContext::drops_flat_on_per_vertex: a custom pixel shader's PerVertexKHR inputs lose their Flat
    // decoration (meaningless on a per-vertex input; Mesa's nir_lower_io mislowers the pair).
    bool device_drops_flat_on_per_vertex = false;
    // The device was created with shaderInt8, shaderInt16, storageBuffer8BitAccess, and storageBuffer16BitAccess:
    // 8- and 16-bit PhysicalStorageBuffer stores emit native Aligned 1/2 OpStore instead of 32-bit CAS loops.
    bool device_storage_8_16bit = false;
    // VkPhysicalDeviceMeshShaderPropertiesEXT::maxPreferredMeshWorkGroupInvocations (32 on RTX 5080, 128 on Radeon;
    // 0 = 128).
    uint32_t mesh_preferred_workgroup = 0;
    // True when native RT was requested (VkBackendConfig::enable_native_rt) and the device enabled VK_KHR_ray_query +
    // VK_KHR_acceleration_structure.
    bool native_ray_query = false;
    // True when VK_KHR_ray_tracing_position_fetch (rayTracingPositionFetch) is enabled alongside native_ray_query.
    bool device_ray_tracing_position_fetch = false;
    // A pixel program of a pipeline whose colour target 0 blends with a second source (SRC1_COLOR, SRC1_ALPHA or their
    // ONE_MINUS forms): its `exp mrt1` is that second source, Location 0 Index 1 (Vulkan "Dual-Source Blending"), not
    // a second target.
    bool dual_src_blend = false;
    // Bitmask of colour targets 0..7 whose RTV format exceeds fp16 precision (R32*_SFLOAT, R16*_UNORM, R16*_SNORM).
    // Shipped FSSM pixel programs encode every colour export with v_cvt_pkrtz_f16_f32 + exp compr as a template that
    // the console rewrites at PSO creation (32_R / 32_ABGR / UNORM16 / SNORM16 in v2.d3d12PipelineCache); bits set here
    // unwrap the pack to export the 32-bit float operand directly, while fp16/8/10/11-bit targets keep RTZ packing.
    uint8_t full_precision_rt_mask = 0;
    // Phase 2B native buffer descriptor heap capabilities (zero-span push @128, bounded SSBO / texel buffers).
    NativeBufferCaps native_buffer_caps;
    // Stage 6C + Stage 2A-2 canonical direct-root descriptor-metadata specialization facts (empty for generic).
    std::vector<ImageClassFact> root_image_classes;
    std::vector<BufferMetaFact> root_buffer_meta;
    std::vector<ImageMetaFact> root_image_meta;
    // Phase 2.2 Tier-1 canonical root-constant (UserData) known-bits specialization facts (empty for generic).
    std::vector<UserDataConstFact> user_data_consts;
    // GDK-GFX-01: opt-in 64-bit 2x2 quad sample mask from push offset 144 (false = 0% SPIR-V overhead, keeps Early-Z).
    bool quad_sample_mask = false;
    // Dead-export pruning: a vertex (no geometry stage) or mesh program writes only the user output words in
    // live_outputs, the linked pixel programs' input_words. false: every output (generic).
    bool prune_outputs = false;
    InterfaceWords live_outputs;
    // Opt-in direct-root CBV -> Uniform Buffer lowering (GFX_CBV_UBO=1; false = generic BDA translation).
    bool auto_cbv_ubo = false;
    // Opt-in direct-root Buffer -> StorageBuffer lowering (GFX_BUF_SSBO=1; false = generic BDA translation).
    bool auto_buf_ssbo = false;
    // Device-capability-gated Vulkan shader extension lowerings.
    bool raw_access_chains = false;
    bool subgroup_partitioned = false;
    // vkd3d-proton paths (VkBackendConfig diag.proven_paths): nested selections in place of single-iteration loop
    // break scopes, as dxil-spirv emits (xlat TargetCaps::no_flat_break_scopes).
    bool no_flat_break_scopes = false;
    // Opt-in unbarriered same-PSO compute dispatch instancing variant (GFX_INSTANCE_COMPUTE_RUNS=1).
    bool batched_compute_dispatch = false;
    // Device-capability-gated VMM/CSD + opt-in wide fast-math (GFX_XLAT_FAST_MATH=0|1|2).
    bool vulkan_memory_model = false;
    bool compute_shader_derivatives = false;
    uint8_t xlat_fast_math = 0;
    // Ignore installed shader overrides and translate the stock program (used on demand to recover stock PS
    // input_words for stock-pruned prebuild manifest matching when an override bypasses stock translation).
    bool ignore_overrides = false;
    // Split geometry (GFX_SPLIT_GEOMETRY, perf-frametime): xlat::Input::mesh_split (1 phase-1 compute, 2 copy-mesh).
    uint8_t mesh_split = 0;
    // perf-frametime gate 67 (5B): a pixel program's override comes from GFX_NATIVE_PS_DIR's set first (the native pack
    // pixel shaders a split draw's copy-mesh pairs with); part of the facts, so such translations are cached apart.
    uint8_t native_ps = 0;

    bool operator==(const TranslationFacts&) const = default;
};

// What the layer offers a provider while it translates: the facts, and two questions fixed for the process.
struct TranslationContext : TranslationFacts {
    // The layer's sampler index (1..) for a console sampler's four words (word 3's index bits ignored). It numbers the
    // specialisation, not the translation: a kept translation is bound through the asker's index each time.
    std::function<uint32_t(const uint32_t words[4])> sampler_index;
    // Whether the device was created with an extension or feature, by its Vulkan name (VkDeviceContext::enables): a
    // translation that needs one it lacks is refused by name. Unset: nothing beyond the base is assumed.
    std::function<bool(std::string_view)> device_enables;
};
// A field added here and not to TranslationFacts is outside every key that keeps translations: put a fact that
// changes a translation in TranslationFacts; widen this only for another process-fixed question.
static_assert(sizeof(TranslationContext) == sizeof(TranslationFacts) + sizeof(TranslationContext::sampler_index) +
                                                sizeof(TranslationContext::device_enables),
              "TranslationContext holds only TranslationFacts and its two process-fixed questions");

// Returns true and fills `out` when a translation of the program (by hash and bytes) exists.
using TranslationProvider = std::function<bool(uint64_t program_hash, const void* bytes, uint64_t size,
                                               const TranslationContext& context, ProgramTranslation& out)>;

void set_translation_provider(TranslationProvider provider);
bool find_translation(uint64_t program_hash, const void* bytes, uint64_t size, const TranslationContext& context,
                      ProgramTranslation& out);
// DIAGNOSIS ONLY (--pass-over-programs): predicate checked before PipelineBinaryStore/prewarm/GPL restores and before
// translation, so passing a program hash always refuses that program cleanly even when cached on disk.
using PassOverQuery = std::function<bool(uint64_t program_hash)>;
void set_pass_over_query(PassOverQuery query);
bool pass_over_query_active() noexcept;
bool is_program_passed_over(uint64_t program_hash) noexcept;
inline constexpr const char* kPassOverRefusalMessage =
    "passed over by --pass-over-programs (DIAGNOSIS ONLY: not refused by the translator)";
// Records a (program_id -> program_hash) mapping without translating, for warm restores from PipelineBinaryStore.
void remember_program_id(uint32_t id, uint64_t program_hash);
// The program a fault record's id names, as the layer names programs: "program 0x<hash> (id 0x<id>)", every program
// that id was given to if more than one, or "program id 0x<id>, given to no program" for an id no translation stated.
std::string program_for_id(uint32_t id);

// The checks the layer makes with a translation's statements (stop loudly naming the list slot).
void require_thread_counts_read(bool by_threads, bool reads_thread_counts, uint32_t list_slot);
// At creation: shared bytes within the stage's limit, a required subgroup size the device can give.
void require_compute_limits(const ProgramTranslation& t, uint32_t max_shared_bytes, uint32_t min_subgroup,
                            uint32_t max_subgroup);
// The same two creation checks as values (empty: accepted), for a build whose caller records a refusal instead of
// stopping (the ahead-of-time build, d3d12_xs.h prebuild_*).
std::string compute_limits_refusal(const ProgramTranslation& t, uint32_t max_shared_bytes, uint32_t min_subgroup,
                                   uint32_t max_subgroup);

// The device's mesh-stage limits (VK_EXT_mesh_shader; the RTX 5080 has 128 invocations, 256 vertices and primitives,
// 28 KiB of group-shared memory) and whether a required subgroup size can be asked of a mesh stage.
struct MeshLimits {
    uint32_t max_invocations = 0, preferred_invocations = 0, max_vertices = 0, max_primitives = 0, max_shared_bytes = 0;
    uint32_t min_subgroup = 0, max_subgroup = 0;
    bool subgroup_size_control = false;
};
// A mesh translation's creation checks as a value (empty: accepted): its declared workgroup, outputs, group-shared
// bytes and required subgroup size against the device's limits.
std::string mesh_limits_refusal(const ProgramTranslation& t, const MeshLimits& limits);

} // namespace host::gfx
