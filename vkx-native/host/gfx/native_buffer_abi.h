#pragma once

// Host-side re-export of the shared Phase 2 native buffer-view ABI (<xlat/native_buffer_abi.h>) plus host-only
// DXGI/Vulkan buffer format classification helpers and accounting stats.

#include "gfx/translator/include/xlat/native_buffer_abi.h"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace host::gfx {

using xlat::native_buf::DeclaredBufferSlot;
using xlat::native_buf::DirectSsboBounds;
using xlat::native_buf::effective_texel_buffer_alignment;
using xlat::native_buf::kBufSsboBaseAlign;
using xlat::native_buf::kBufSsboBaseBinding;
using xlat::native_buf::kCbvUboBaseAlignBytes;
using xlat::native_buf::kCbvUboBaseBinding;
using xlat::native_buf::kCbvUboBiasMask;
using xlat::native_buf::kCbvUboMaxBytes;
using xlat::native_buf::kCbvUboMaxDeltaBytes;
using xlat::native_buf::kDeclaredBufferAccessRead;
using xlat::native_buf::kDeclaredBufferAccessWrite;
using xlat::native_buf::kMaxBufSsboSlots;
using xlat::native_buf::kMaxCbvUboSlots;
using xlat::native_buf::kNativeBufferAbiVersion;
using xlat::native_buf::kNativeBufferSet;
using xlat::native_buf::kNativeBufferWitnessHeaderBytes;
using xlat::native_buf::kNativeBufferWitnessMaxEntries;
using xlat::native_buf::kNativeBufferWitnessPushOffset;
using xlat::native_buf::kNativeBufferWitnessTableBinding;
using xlat::native_buf::kNativeStorageBufferBinding;
using xlat::native_buf::kNativeStorageTexelBufferBinding;
using xlat::native_buf::kNativeUniformTexelBufferBinding;
using xlat::native_buf::kPushDataBytes;
using xlat::native_buf::kQuadSampleMaskPushOffset;
using xlat::native_buf::kWitnessFlagExactDwordExtent;
using xlat::native_buf::kWitnessFlagIdentitySwizzle;
using xlat::native_buf::kWitnessFlagReadOnly;
using xlat::native_buf::kWitnessFlagSingleSpan;
using xlat::native_buf::kWitnessGfx10FmtMask;
using xlat::native_buf::kWitnessGfx10FmtShift;
using xlat::native_buf::kWitnessKindMask;
using xlat::native_buf::kWitnessTableSlotMask;
using xlat::native_buf::kWitnessTableSlotRoot;
using xlat::native_buf::kWitnessTableSlotShift;
using xlat::native_buf::kZeroSpanMinBytes;
using xlat::native_buf::kZeroSpanPushOffset;
using xlat::native_buf::NativeBufferCaps;
using xlat::native_buf::NativeBufferWitnessEntry;
using xlat::native_buf::NativeBufferWitnessTable;
using xlat::native_buf::pack_witness_flags;
using xlat::native_buf::unpack_witness_gfx10_format;
using xlat::native_buf::unpack_witness_kind;
using xlat::native_buf::unpack_witness_table_slot;
using xlat::native_buf::witness_entry_matches;
using NativeBufferViewKind = xlat::native_buf::ViewKind;

namespace batched_cs = xlat::batched_cs;

// Tier 1 Multi-Draw Mesh-Shader Folding (`BATCHED_MESH_DRAW` / SPIR-V `BuiltIn DrawIndex`):
// `native-v1` mesh (+ optional pixel) shaders read per-draw root arguments and resource-heap table offsets
// from Set 2 binding 0 (`gNativeTable0`), indexed as `drawIndex * 32u + ...` over a 64 KiB `RootTableArena` chunk
// (at most `kMaxDrawsPerRun = 512` 128-byte records). MS reads `BuiltIn DrawIndex`; PS receives it per-primitive
// at `[[vk::location(31)]]` (`PerPrimitiveEXT`).
namespace batched_ms {
inline constexpr uint32_t kMaxDrawsPerRun = 512;

struct alignas(16) DrawRecord {
    uint64_t res_base = 0;           // +0  (words 0..1)
    uint64_t smp_base = 0;           // +8  (words 2..3)
    uint32_t args[12] = {};          // +16 (words 4..15): guest root args P[0..11] (native-v1 root views resolved)
    uint32_t table_heap_off[4] = {}; // +64 (words 16..19): byte offset of direct tables 0..2 in gNativeHeapWords
    uint32_t sampler_heap_idx = 0;   // +80 (word 20): Set 3 binding 0 SSBO index for sampler heap words (0 if unused)
    uint32_t reserved[11] = {};      // +84..127 (words 21..31)
};
static_assert(sizeof(DrawRecord) == 128);
static_assert(offsetof(DrawRecord, args) == 16);
static_assert(offsetof(DrawRecord, table_heap_off) == 64);
static_assert(offsetof(DrawRecord, sampler_heap_idx) == 80);
static_assert(size_t(kMaxDrawsPerRun) * sizeof(DrawRecord) == 65536);
} // namespace batched_ms

// True for DXGI_FORMAT_*_TYPELESS values, which have no concrete numeric interpretation for typed texel buffers
// (they use raw/dword SSBO views instead).
inline constexpr bool is_dxgi_typeless_format(uint32_t dxgi) noexcept {
    switch (dxgi) {
    case 1:  // R32G32B32A32_TYPELESS
    case 5:  // R32G32B32_TYPELESS
    case 9:  // R16G16B16A16_TYPELESS
    case 15: // R32G32_TYPELESS
    case 19: // R32G8X24_TYPELESS
    case 23: // R10G10B10A2_TYPELESS
    case 27: // R8G8B8A8_TYPELESS
    case 33: // R16G16_TYPELESS
    case 39: // R32_TYPELESS
    case 44: // R24G8_TYPELESS
    case 48: // R8G8_TYPELESS
    case 53: // R16_TYPELESS
    case 60: // R8_TYPELESS
    case 70: // BC1_TYPELESS
    case 73: // BC2_TYPELESS
    case 76: // BC3_TYPELESS
    case 79: // BC4_TYPELESS
    case 82: // BC5_TYPELESS
    case 90: // B8G8R8A8_TYPELESS
    case 92: // B8G8R8X8_TYPELESS
    case 94: // BC6H_TYPELESS
    case 97: // BC7_TYPELESS
        return true;
    default:
        return false;
    }
}

// True for 3-component buffer formats subject to Vulkan's three-component texel buffer alignment rule.
inline constexpr bool is_three_component_vk_format(VkFormat f) noexcept {
    switch (f) {
    case VK_FORMAT_R32G32B32_UINT:
    case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R16G16B16_UNORM:
    case VK_FORMAT_R16G16B16_SNORM:
    case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16_SFLOAT:
    case VK_FORMAT_R8G8B8_UNORM:
    case VK_FORMAT_R8G8B8_SNORM:
    case VK_FORMAT_R8G8B8_UINT:
    case VK_FORMAT_R8G8B8_SINT:
        return true;
    default:
        return false;
    }
}

// Bit-exact Vulkan texel buffer view format: pure 32-bit float formats (R32*_FLOAT) perform no conversion on
// RDNA2 and may hold raw 32-bit payloads (packed integers / subnormals / NaN sentinels). Aliasing them to
// VK_FORMAT_R32*_UINT avoids Vulkan FTZ / NaN canonicalization while texel_witness() selects cls=2/3 and
// preserves 1.0f (0x3f800000) in missing W lanes (both in-bounds and OOB).
inline constexpr VkFormat native_texel_vk_format(VkFormat f) noexcept {
    switch (f) {
    case VK_FORMAT_R32_SFLOAT:
        return VK_FORMAT_R32_UINT;
    case VK_FORMAT_R32G32_SFLOAT:
        return VK_FORMAT_R32G32_UINT;
    case VK_FORMAT_R32G32B32_SFLOAT:
        return VK_FORMAT_R32G32B32_UINT;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return VK_FORMAT_R32G32B32A32_UINT;
    default:
        return f;
    }
}

// Required VkFormatProperties3::bufferFeatures bits for a StorageTexelBuffer view bound through
// OpTypeImage(..., ImageFormat Unknown) in spv_mem_native.cpp: Vulkan VUIDs 07029-07030 apply per access
// (STORAGE_WRITE_WITHOUT_FORMAT when written, STORAGE_READ_WITHOUT_FORMAT when read; conservatively both when
// access_flags is unspecified / 0).
inline constexpr VkFormatFeatureFlags2 storage_texel_required_format_features(uint16_t access_flags) noexcept {
    const uint16_t rw = access_flags & (kDeclaredBufferAccessRead | kDeclaredBufferAccessWrite);
    VkFormatFeatureFlags2 req = VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT;
    if (rw == 0u || (rw & kDeclaredBufferAccessRead) != 0u)
        req |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
    if (rw == 0u || (rw & kDeclaredBufferAccessWrite) != 0u)
        req |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    return req;
}

// Host-side CPU and heap-capacity accounting counters for native buffer descriptors.
struct NativeBufferHeapStats {
    uint64_t published_ssbo = 0;
    uint64_t published_utexel = 0;
    uint64_t published_stexel = 0;
    uint32_t live_ssbo = 0;
    uint32_t live_utexel = 0;
    uint32_t live_stexel = 0;
    uint32_t peak_ssbo = 0;
    uint32_t peak_utexel = 0;
    uint32_t peak_stexel = 0;
    uint32_t cap_ssbo = 0;
    uint32_t cap_utexel = 0;
    uint32_t cap_stexel = 0;
    uint64_t heap_bytes_ssbo = 0;
    uint64_t heap_bytes_utexel = 0;
    uint64_t heap_bytes_stexel = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t unmap_evictions = 0;
    uint64_t retired_releases = 0;
    uint64_t slot_recycles = 0;
    uint64_t miss_multi_span = 0;
    uint64_t miss_unaligned = 0;
    uint64_t miss_format = 0;
    uint64_t miss_capacity = 0;
    uint64_t miss_range = 0;
    uint64_t tracked_slots_written = 0;
    uint64_t tracked_slots_copied = 0;
    uint64_t tracked_slots_cleared = 0;
};

} // namespace host::gfx
