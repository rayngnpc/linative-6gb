#pragma once

// Xbox texture layout library (xg_xs.dll): XGCreateTextureComputer, XGSuggestSwizzleMode, and
// XGTextureAddressComputer (slots 1, 2, 6, 8, 9, 10) per Q24 (native/areas/graphics/q24-texture-layout.md).
// Also supplies authoritative footprint size/alignment for Device slots 25 and 108 so device allocation
// queries agree with XG layouts.

#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"

namespace host {
class ImportRegistry;
}

namespace host::gfx {

// Console layout values (Q24 / GDK 2026.10 xg_xs.h XG_TEXTURE_LAYOUT)
inline constexpr uint32_t kXgLayoutDefault = 0x000u;
inline constexpr uint32_t kXgLayoutRowMajor = 0x001u;
inline constexpr uint32_t kXgLayout64kbUndefined = 0x002u;
inline constexpr uint32_t kXgLayout64kbStandard = 0x003u;
inline constexpr uint32_t kXgLayoutLinear = 0x100u; // ADDR_SW_LINEAR
inline constexpr uint32_t kXgLayout256bD = 0x102u;  // ADDR_SW_256B_D
inline constexpr uint32_t kXgLayout4kbS = 0x105u;   // ADDR_SW_4KB_S
inline constexpr uint32_t kXgLayout64kbS = 0x109u;  // ADDR_SW_64KB_S
inline constexpr uint32_t kXgLayout64kbD = 0x10au;  // ADDR_SW_64KB_D

// XG_PLANE_USAGE (xg_xs.h:287)
inline constexpr uint32_t kXgPlaneUsageUnused = 0u;
inline constexpr uint32_t kXgPlaneUsageDefault = 1u;

// XG_SUGGEST_SWIZZLE_MODE_FLAGS (xg_xs.h:665)
inline constexpr uint32_t kXgSuggestSwizzleFlagNone = 0u;
inline constexpr uint32_t kXgSuggestSwizzleFlagOptimizeForPerformance = 1u;
inline constexpr uint32_t kXgSuggestSwizzleFlagOptimizeForMemoryFootprint = 2u;

// Exact layout structs matching GDK 2026.10 xg_xs.h (486..565) and retail the title callers
// (0x140979c48 & 0x14512198a allocate 0x1b98 / 0x1ba0 stack frames holding the 0x1b40-byte XG_RESOURCE_LAYOUT;
// 0x145121aa4 copies one 0x6c8-byte plane from layout + 0x18 + plane * 0x6c8, i.e. rsp+0x78 + plane*0x6c8).
struct XgMipLayout {
    uint64_t size_bytes;                 // +0x00: byte size of mip region (read at 0x140979cb6, 0x14512186f)
    uint64_t offset_bytes;               // +0x08: byte offset from plane start (read at 0x14512186a, 0x14555eaf9)
    uint64_t slice_2d_size_bytes;        // +0x10: byte stride between 2D slices (read at 0x140979cc2, 0x145121874)
    uint32_t pitch_pixels;               // +0x18: padded width in pixels (padded_width * block_width)
    uint32_t pitch_bytes;                // +0x1c: row pitch in bytes (read at 0x140979cac, 0x145121879, 0x14555eae8)
    uint32_t alignment_bytes;            // +0x20: 0x100 for linear/256B/tail, tile_bytes for standard macro-tiled
    uint32_t padded_width;               // +0x24: PaddedWidthElements
    uint32_t padded_height;              // +0x28: PaddedHeightElements
    uint32_t padded_depth;               // +0x2c: PaddedDepthOrArraySize
    uint32_t width_elements;             // +0x30: WidthElements
    uint32_t height_elements;            // +0x34: HeightElements
    uint32_t width_pixels;               // +0x38: WidthPixels
    uint32_t height_pixels;              // +0x3c: HeightPixels
    uint32_t depth_or_slices;            // +0x40: DepthOrArraySize
    uint32_t sample_count;               // +0x44: SampleCount
    uint32_t swizzle_mode;               // +0x48: raw XG_SWIZZLE_MODE (0..31)
    uint32_t pad0;                       // +0x4c
    uint64_t bank_rotation_address_mask; // +0x50: BankRotationAddressBitMask
    uint64_t bank_rotation_bytes_slice;  // +0x58: BankRotationBytesPerSlice
    uint32_t slice_depth_elements;       // +0x60: SliceDepthElements (1 for 1D/2D/linear-3D, tile_d for thick 3D)
    uint32_t is_mip_tail;                // +0x64: IsMipTail (0 or 1)
    uint32_t mip_tail_offset_elements_x : 11; // +0x68: MipTailOffsetElementsX
    uint32_t mip_tail_offset_elements_y : 11; //        MipTailOffsetElementsY
    uint32_t mip_tail_offset_elements_z : 10; //        MipTailOffsetElementsZ
    uint32_t pad1;                            // +0x6c
};
static_assert(sizeof(XgMipLayout) == 0x70);
static_assert(offsetof(XgMipLayout, size_bytes) == 0x00);
static_assert(offsetof(XgMipLayout, offset_bytes) == 0x08);
static_assert(offsetof(XgMipLayout, slice_2d_size_bytes) == 0x10);
static_assert(offsetof(XgMipLayout, pitch_pixels) == 0x18);
static_assert(offsetof(XgMipLayout, pitch_bytes) == 0x1c);
static_assert(offsetof(XgMipLayout, alignment_bytes) == 0x20);
static_assert(offsetof(XgMipLayout, padded_width) == 0x24);
static_assert(offsetof(XgMipLayout, width_elements) == 0x30);
static_assert(offsetof(XgMipLayout, width_pixels) == 0x38);
static_assert(offsetof(XgMipLayout, depth_or_slices) == 0x40);
static_assert(offsetof(XgMipLayout, sample_count) == 0x44);
static_assert(offsetof(XgMipLayout, swizzle_mode) == 0x48);
static_assert(offsetof(XgMipLayout, bank_rotation_address_mask) == 0x50);
static_assert(offsetof(XgMipLayout, slice_depth_elements) == 0x60);
static_assert(offsetof(XgMipLayout, is_mip_tail) == 0x64);

struct XgPlaneLayout {
    uint32_t usage;      // +0x00: XG_PLANE_USAGE
    uint32_t pad0;       // +0x04
    uint64_t size_bytes; // +0x08: SizeBytes
    union {
        uint64_t slice_size_bytes;   // +0x10: SliceSizeBytes (read at 0x145121854, 0x14555eaf5)
        uint64_t array_slice_stride; // legacy alias
    };
    uint64_t base_offset_bytes;    // +0x18: BaseOffsetBytes
    uint64_t base_alignment_bytes; // +0x20: BaseAlignmentBytes
    uint32_t bytes_per_element;    // +0x28: BytesPerElement
    uint32_t standard_mip_count;   // +0x2c: StandardMipCount
    uint32_t mip_tail_mip_count;   // +0x30: MipTailMipCount
    uint32_t pad1;                 // +0x34
    XgMipLayout mip_layout[15];    // +0x38..0x6c7 (15 * 0x70 = 0x690; 0x38 + 0x690 = 0x6c8)
};
static_assert(sizeof(XgPlaneLayout) == 0x6c8);
static_assert(offsetof(XgPlaneLayout, usage) == 0x00);
static_assert(offsetof(XgPlaneLayout, size_bytes) == 0x08);
static_assert(offsetof(XgPlaneLayout, slice_size_bytes) == 0x10);
static_assert(offsetof(XgPlaneLayout, array_slice_stride) == 0x10);
static_assert(offsetof(XgPlaneLayout, base_offset_bytes) == 0x18);
static_assert(offsetof(XgPlaneLayout, base_alignment_bytes) == 0x20);
static_assert(offsetof(XgPlaneLayout, bytes_per_element) == 0x28);
static_assert(offsetof(XgPlaneLayout, standard_mip_count) == 0x2c);
static_assert(offsetof(XgPlaneLayout, mip_tail_mip_count) == 0x30);
static_assert(offsetof(XgPlaneLayout, mip_layout) == 0x38);

struct XgResourceLayout {
    uint64_t size_bytes;           // +0x00
    uint64_t base_alignment_bytes; // +0x08
    uint32_t mip_levels;           // +0x10
    uint32_t planes;               // +0x14
    XgPlaneLayout plane[4];        // +0x18..0x1b37 (stride 0x6c8, 4 planes)
    uint32_t dimension;            // +0x1b38
    uint32_t pad0;                 // +0x1b3c
};
static_assert(sizeof(XgResourceLayout) == 0x1b40);
static_assert(offsetof(XgResourceLayout, mip_levels) == 0x10);
static_assert(offsetof(XgResourceLayout, planes) == 0x14);
static_assert(offsetof(XgResourceLayout, plane) == 0x18);
static_assert(offsetof(XgResourceLayout, dimension) == 0x1b38);

// Slot 10 (GetResourceTiling) outputs (Q24, matching public D3D12 tiling structs)
struct XgPackedMipInfo {
    uint8_t num_standard_mips;                // +0x00
    uint8_t num_packed_mips;                  // +0x01
    uint16_t pad;                             // +0x02
    uint32_t num_tiles_for_packed_mips;       // +0x04
    uint32_t start_tile_index_in_overall_res; // +0x08
};
static_assert(sizeof(XgPackedMipInfo) == 12);

struct XgTileShape {
    uint32_t width_in_texels;
    uint32_t height_in_texels;
    uint32_t depth_in_texels;
};
static_assert(sizeof(XgTileShape) == 12);

struct XgSubresourceTiling {
    uint32_t width_in_tiles;                  // +0x00
    uint16_t height_in_tiles;                 // +0x04
    uint16_t depth_in_tiles;                  // +0x06
    uint32_t start_tile_index_in_overall_res; // +0x08
};
static_assert(sizeof(XgSubresourceTiling) == 12);

// Format helper shared between XG and Vulkan backend (returns bytes_per_element == 0 if unverified/unknown)
struct FormatMetrics {
    uint32_t bytes_per_element; // block bytes for BC, texel bytes for uncompressed; 0 if unknown/unverified
    uint32_t block_width;       // 4 for BC, 1 otherwise
    uint32_t block_height;      // 4 for BC, 1 otherwise
    bool is_bc;
};
FormatMetrics format_metrics(uint32_t dxgi_format) noexcept;

// Distinct intra-tile origin metadata for a mip (kept separate from XgMipLayout's macroblock range
// [offset_bytes, offset_bytes + size_bytes) so packed tail mips never advertise out-of-tile ranges).
struct XgMipTailOrigin {
    bool in_tail = false;
    uint32_t tile_x = 0;               // element X origin inside shared tail macroblock
    uint32_t tile_y = 0;               // element Y origin inside shared tail macroblock
    uint32_t tile_z = 0;               // element Z origin inside shared tail macroblock (3D)
    uint32_t in_tile_origin_bytes = 0; // byte offset of element (0,0,0) inside the shared tail tile
};

bool xg_get_mip_tail_origin(void* com_computer, uint32_t mip, XgMipTailOrigin& out) noexcept;

// Where each element of a subresource sits in the tiled bytes, for a detiler other than CopyFromSubresource (the GPU
// pass, gpu_detile.h). Element (x, y, z) (z: a volume mip's depth slice, else 0) is at
//   linear: base + z * z_stride + y * row_pitch + x * bytes_per_element
//   tiled:  base + (z >> log2_tile_d) * z_stride + ((y >> log2_tile_h) * tiles_x + (x >> log2_tile_w)) * tile_bytes
//           + luts[lut_x + (x % tile_w) + origin_x] + luts[lut_y + (y % tile_h) + origin_y]
//           + luts[lut_z + (z % tile_d) + origin_z]
// with `luts` = xg_swizzle_luts(): the equation CopyFromSubresource and GetTexelElementOffsetBytes use.
struct XgSubresourceAddressing {
    uint64_t base = 0;
    uint64_t z_stride = 0;
    uint32_t row_pitch = 0;
    uint32_t tiles_x = 0, tile_bytes = 0;
    uint32_t log2_tile_w = 0, log2_tile_h = 0, log2_tile_d = 0;
    bool linear = false;
    uint32_t origin_x = 0, origin_y = 0, origin_z = 0;
    uint32_t lut_x = 0, lut_y = 0, lut_z = 0;
    uint32_t width_elements = 0, height_elements = 0, depth = 1; // the extent CopyFromSubresource copies
    uint32_t bytes_per_element = 0;
};
// Every subresource's, in XG's order (slice * mips + mip; a volume's subresource is a mip with all its slices).
// Stops loudly on what XGCreateTextureComputer stops on.
void xg_subresource_addressing(const D3D12ResourceDesc& desc, std::vector<XgSubresourceAddressing>& out);
// Byte span [begin, end) of one XG subresource relative to layout start (end = next distinct subresource base, or
// layout_bytes), computed once per Image in O(S log S) so hot paths (dirty mip masks, detile source ranges, per-page
// release, slot-70 residency) read a flat table with zero allocations or O(S^2) walks.
struct XgMipSpan {
    uint64_t begin = 0;
    uint64_t end = 0;
    uint32_t mip = 0;
};
struct XgLayoutSpans {
    uint64_t layout_bytes = 0;
    uint32_t layout_mips = 0;
    std::vector<XgMipSpan> spans;

    // Exact XG byte end of mips [first_mip .. layout_mips - 1] (0 if out of range or empty).
    uint64_t bytes_from_mip(uint32_t first_mip) const noexcept;
};
// Computes the subresource byte spans for `desc` in O(S log S). Returns empty for buffers, MSAA, or two-plane
// depth-stencil formats whose tiled bytes are never read raw.
XgLayoutSpans xg_compute_layout_spans(const D3D12ResourceDesc& desc);
// Every swizzle mode's per-axis in-tile byte offsets in one table; entry 0 is 0 (the z axis of a 2D mode).
const std::vector<uint32_t>& xg_swizzle_luts();

// Shared CPU XG reference detiler (used by both the checking-mode GPU-vs-CPU detile spot-checker and the detile test
// suites). Detiles one XG subresource (`slice * mip_levels + mip`, or `mip` for 3D volumes) into tightly-packed linear
// bytes (`row_pitch = width_elements * bytes_per_element`, `slice_pitch = row_pitch * height_elements`).
// Supports uncompressed and BCn 1D/2D/array/cube/3D layouts matching `GpuDetiler`.
// Returns false if `desc` is unsupported (e.g., MSAA or two-plane depth-stencil) or `subresource` is out of range.
bool xg_cpu_detile_subresource(const D3D12ResourceDesc& desc, uint32_t subresource, const uint8_t* tiled_src,
                               uint64_t tiled_bytes, std::vector<uint8_t>& out_linear,
                               uint32_t* out_row_pitch = nullptr, uint32_t* out_slice_pitch = nullptr);

// Paged variant: reads tiled bytes through a 64 KiB page table `page_ptrs[0..page_count)`, where byte offset `off`
// from layout origin maps to page `(layout_va_offset + off) >> 16` at offset `(layout_va_offset + off) & 0xffff`.
// Null or out-of-range page entries read as zeros (matching hardware zero-page / region-end padding).
bool xg_cpu_detile_subresource_paged(const D3D12ResourceDesc& desc, uint32_t subresource,
                                     const uint8_t* const* page_ptrs, size_t page_count, uint64_t layout_va_offset,
                                     std::vector<uint8_t>& out_linear, uint32_t* out_row_pitch = nullptr,
                                     uint32_t* out_slice_pitch = nullptr);

// Byte bounds [first_byte, end_byte) relative to `a.base` that a detiler (including `detile.comp`'s 4-byte aligned
// dword reads for elements under 4 bytes) can read of the subresource. Returns {0, 0} when empty.
std::pair<uint64_t, uint64_t> xg_subresource_read_bounds(const XgSubresourceAddressing& a,
                                                         const std::vector<uint32_t>& luts) noexcept;

// Computes the half-open 64 KiB page range [out_p0, out_p1) relative to `(layout_origin & ~0xffff)` read by
// `subresource` of `desc` (using `xg_subresource_read_bounds`). Returns false if `desc` or `subresource` is
// unsupported/empty.
bool xg_subresource_page_range(const D3D12ResourceDesc& desc, uint32_t subresource, uint64_t layout_va_offset,
                               uint32_t& out_p0, uint32_t& out_p1);

// Computes size & alignment for any D3D12ResourceDesc / XG_RESOURCE_DESC (used by Device slots 25 & 108).
D3D12ResourceAllocationInfo compute_resource_allocation_info(const D3D12ResourceDesc& desc) noexcept;
// A multisampled texture's: sufficient whatever swizzle mode the console chose (its bytes are never used raw).
D3D12ResourceAllocationInfo msaa_allocation_bound(const D3D12ResourceDesc& desc) noexcept;
// The console's D16_UNORM_S8_UINT (DXGI 118): its depth and stencil planes and HTILE, sufficient whatever their layout.
D3D12ResourceAllocationInfo d16s8_allocation_bound(const D3D12ResourceDesc& desc) noexcept;

// Registers xg_xs.dll!XGCreateTextureComputer and xg_xs.dll!XGSuggestSwizzleMode.
void register_xg_imports(ImportRegistry& registry);

extern "C" {
GFX_MS_ABI int32_t host_XGCreateTextureComputer(const D3D12ResourceDesc* desc, void** out_computer);
GFX_MS_ABI int32_t host_XGSuggestSwizzleMode(const D3D12ResourceDesc* desc, uint32_t flags, uint32_t* out_layout);
}

} // namespace host::gfx
