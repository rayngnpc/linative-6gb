#include "gfx/xg_layout.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <new>
#include <type_traits>

#include "loader/import_registry.h"

namespace host::gfx {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    if (a <= 1)
        return v;
    return (v + a - 1) & ~(a - 1);
}

inline uint32_t align_up32(uint32_t v, uint32_t a) noexcept {
    if (a <= 1)
        return v;
    return (v + a - 1) & ~(a - 1);
}

inline uint32_t visible_mip_elements(uint32_t base_texels, uint32_t block_dim, uint32_t mip) noexcept {
    // Matches the game's visible linear mip size helpers (0x145151ee0 + 0x145151f10):
    // floor-shift texels first, then round up to BC blocks.
    const uint32_t vis_texels = std::max(1u, base_texels >> mip);
    return (vis_texels + block_dim - 1u) / block_dim;
}

inline bool is_two_plane_depth_stencil(uint32_t dxgi_format) noexcept {
    return dxgi_format == 19u || dxgi_format == 20u || dxgi_format == 44u || dxgi_format == 45u || dxgi_format == 118u;
}

inline uint32_t log2_bpe(uint32_t bpe) noexcept {
    switch (bpe) {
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
        return UINT32_MAX;
    }
}

[[noreturn]] __attribute__((noinline, cold)) void stop_xg_unverified(const char* why, const char* what, uint32_t value,
                                                                     uint64_t caller_rip) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "xg_layout: unverified combination: %s (0x%x / %u)", what, value, value);
    stop_loudly_reason("xg_layout", why, buf, caller_rip);
}

// MS-ABI cold error trampoline so GFX_MS_ABI hot paths (xg_get_texel_offset, xg_get_mip_level_offset_bytes) never
// spill Win64 callee-saved XMM6-15 / RDI / RSI on their fast path just because of a SysV cold call.
[[noreturn]] __attribute__((noinline, cold)) GFX_MS_ABI void
stop_xg_unverified_ms(const char* why, const char* what, uint32_t value, uint64_t caller_rip) {
    stop_xg_unverified(why, what, value, caller_rip);
}

// GFX10.3 / RDNA2 (RbPlus) intra-tile byte-offset bit equations verified against:
//   - real package bytes (textures.rpf lut_identity, lighting.ttpf[132], ttdb_graphics 3D #200/#575/#901,
//     2D 1B/2B/4B/8B/16B, cubes, and 2D arrays), and
//   - AMD's standalone GFX10.3 address library oracle (Q46).
// Encoding per bit position:
//   0         -> constant 0 (sub-element byte index bits)
//   1..16     -> X coordinate bit (entry - 1)
//  -1..-16    -> Y coordinate bit (-entry - 1)
//   101..116  -> Z coordinate bit (entry - 101) [3D thick only]
constexpr int8_t kPatterns256b[5][8] = {
    {1, 2, 3, -2, -1, -3, 4, -4}, // bpe = 1 (16x16)
    {0, 1, 2, 3, -1, -2, -3, 4},  // bpe = 2 (16x8)
    {0, 0, 1, 2, -1, -2, 3, -3},  // bpe = 4 (8x8)
    {0, 0, 0, 1, -1, 2, 3, -2},   // bpe = 8 (8x4)
    {0, 0, 0, 0, 1, -1, 2, -2},   // bpe = 16 (4x4)
};

constexpr int8_t kPatterns4k[5][12] = {
    {1, 2, 3, 4, -1, -2, -3, -4, -5, 5, -6, 6}, // bpe = 1 (64x64)
    {0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6},  // bpe = 2 (64x32)
    {0, 0, 1, 2, -1, -2, -3, 3, -4, 4, -5, 5},  // bpe = 4 (32x32) - verified on lut_identity
    {0, 0, 0, 1, -1, -2, 2, 3, -3, 4, -4, 5},   // bpe = 8 (32x16)
    {0, 0, 0, 0, -1, -2, 1, 2, -3, 3, -4, 4},   // bpe = 16 (16x16)
};

constexpr int8_t kPatterns64k[5][16] = {
    {1, 2, 3, -2, -1, -3, 4, -4, -5, 5, -6, 6, -7, 7, -8, 8}, // bpe = 1 (256x256)
    {0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8},  // bpe = 2 (256x128)
    {0, 0, 1, 2, -1, -2, 3, -3, -4, 4, -5, 5, -6, 6, -7, 7},  // bpe = 4 (128x128) - RDNA2 RbPlus
    {0, 0, 0, 1, -1, 2, 3, -2, -3, 4, -4, 5, -5, 6, -6, 7},   // bpe = 8 (128x64)
    {0, 0, 0, 0, 1, -1, 2, -2, -3, 3, -4, 4, -5, 5, -6, 6},   // bpe = 16 (64x64) - verified on lighting.ttpf[132]
};

// SW_64KB_S (0x109): 4KB_S's equation continued through bit 15, read from AMD's GFX10.3 address library (Q46
// oracle, 2026-11-24: the address of each single-bit x and y); the block is 64KB_D's.
constexpr int8_t kPatterns64kS[5][16] = {
    {1, 2, 3, 4, -1, -2, -3, -4, -5, 5, -6, 6, -7, 7, -8, 8}, // bpe = 1 (256x256)
    {0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8},  // bpe = 2 (256x128)
    {0, 0, 1, 2, -1, -2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7},  // bpe = 4 (128x128)
    {0, 0, 0, 1, -1, -2, 2, 3, -3, 4, -4, 5, -5, 6, -6, 7},   // bpe = 8 (128x64)
    {0, 0, 0, 0, -1, -2, 1, 2, -3, 3, -4, 4, -5, 5, -6, 6},   // bpe = 16 (64x64)
};

constexpr int8_t kPatterns4k3d[5][12] = {
    {1, 2, 101, -1, 102, -2, 3, 103, -3, 4, 104, -4}, // bpe = 1 (16x16x16)
    {0, 1, 101, -1, 102, -2, 2, 103, -3, 3, 104, -4}, // bpe = 2 (8x16x16) - verified on ttdb_graphics #901
    {0, 0, 1, -1, 101, -2, 2, 102, -3, 3, 103, -4},   // bpe = 4 (8x16x8)
    {0, 0, 0, 1, 101, -1, 2, 102, -2, 3, 103, -3},    // bpe = 8 (8x8x8) - verified on ttdb_graphics #200 & #575
    {0, 0, 0, 0, 101, -1, 1, 102, -2, 2, 103, -3},    // bpe = 16 (4x8x8)
};

// Precomputed compile-time axis LUTs: since every non-XOR pattern assigns each output bit to a single axis,
// intra_tile_byte_offset(xx, yy) == x_lut[xx] + y_lut[yy] (and + z_lut[zz] for 3D).
struct SwizzleLut2D {
    std::array<uint16_t, 256> x{};
    std::array<uint16_t, 256> y{};
};

struct SwizzleLut3D {
    std::array<uint16_t, 16> x{};
    std::array<uint16_t, 16> y{};
    std::array<uint16_t, 16> z{};
};

template <size_t NBits> constexpr SwizzleLut2D make_lut_2d(const int8_t (&pat)[NBits]) {
    SwizzleLut2D lut{};
    for (uint32_t v = 0; v < 256u; ++v) {
        uint16_t ox = 0;
        uint16_t oy = 0;
        for (size_t bit = 0; bit < NBits; ++bit) {
            const int8_t s = pat[bit];
            if (s > 0)
                ox |= static_cast<uint16_t>(((v >> static_cast<uint32_t>(s - 1)) & 1u) << bit);
            else if (s < 0)
                oy |= static_cast<uint16_t>(((v >> static_cast<uint32_t>(-s - 1)) & 1u) << bit);
        }
        lut.x[v] = ox;
        lut.y[v] = oy;
    }
    return lut;
}

constexpr SwizzleLut3D make_lut_3d(const int8_t (&pat)[12]) {
    SwizzleLut3D lut{};
    for (uint32_t v = 0; v < 16u; ++v) {
        uint16_t ox = 0;
        uint16_t oy = 0;
        uint16_t oz = 0;
        for (size_t bit = 0; bit < 12u; ++bit) {
            const int8_t s = pat[bit];
            if (s >= 101)
                oz |= static_cast<uint16_t>(((v >> static_cast<uint32_t>(s - 101)) & 1u) << bit);
            else if (s > 0)
                ox |= static_cast<uint16_t>(((v >> static_cast<uint32_t>(s - 1)) & 1u) << bit);
            else if (s < 0)
                oy |= static_cast<uint16_t>(((v >> static_cast<uint32_t>(-s - 1)) & 1u) << bit);
        }
        lut.x[v] = ox;
        lut.y[v] = oy;
        lut.z[v] = oz;
    }
    return lut;
}

constexpr std::array<SwizzleLut2D, 5> kLut256b = {
    make_lut_2d(kPatterns256b[0]), make_lut_2d(kPatterns256b[1]), make_lut_2d(kPatterns256b[2]),
    make_lut_2d(kPatterns256b[3]), make_lut_2d(kPatterns256b[4]),
};
constexpr std::array<SwizzleLut2D, 5> kLut4k = {
    make_lut_2d(kPatterns4k[0]), make_lut_2d(kPatterns4k[1]), make_lut_2d(kPatterns4k[2]),
    make_lut_2d(kPatterns4k[3]), make_lut_2d(kPatterns4k[4]),
};
constexpr std::array<SwizzleLut2D, 5> kLut64k = {
    make_lut_2d(kPatterns64k[0]), make_lut_2d(kPatterns64k[1]), make_lut_2d(kPatterns64k[2]),
    make_lut_2d(kPatterns64k[3]), make_lut_2d(kPatterns64k[4]),
};
constexpr std::array<SwizzleLut2D, 5> kLut64kS = {
    make_lut_2d(kPatterns64kS[0]), make_lut_2d(kPatterns64kS[1]), make_lut_2d(kPatterns64kS[2]),
    make_lut_2d(kPatterns64kS[3]), make_lut_2d(kPatterns64kS[4]),
};
constexpr std::array<SwizzleLut3D, 5> kLut4k3d = {
    make_lut_3d(kPatterns4k3d[0]), make_lut_3d(kPatterns4k3d[1]), make_lut_3d(kPatterns4k3d[2]),
    make_lut_3d(kPatterns4k3d[3]), make_lut_3d(kPatterns4k3d[4]),
};

// 256B microblock element dimensions for packed mip-tail geometry by log2(bpe).
constexpr uint32_t kMicro2dW[5] = {16, 16, 8, 8, 4};
constexpr uint32_t kMicro2dH[5] = {16, 8, 8, 4, 4};

constexpr uint32_t kTile3d4kW[5] = {16, 8, 8, 8, 4};
constexpr uint32_t kTile3d4kH[5] = {16, 16, 16, 8, 8};
constexpr uint32_t kTile3d4kD[5] = {16, 16, 8, 8, 8};

constexpr uint32_t kMicro3dW[5] = {8, 4, 4, 4, 2};
constexpr uint32_t kMicro3dH[5] = {4, 4, 4, 2, 2};
constexpr uint32_t kMicro3dD[5] = {8, 8, 4, 4, 4};

struct TileDims {
    uint32_t tile_w_elem;  // tile width in elements (blocks for BC, texels otherwise)
    uint32_t tile_h_elem;  // tile height in elements
    uint32_t tile_d_elem;  // tile depth in slices (1 for 2D/1D, 8 or 16 for thick 3D)
    uint32_t tile_bytes;   // 256, 4096, or 65536
    uint32_t base_align;   // base alignment in bytes
    uint32_t micro_w_elem; // 256B microblock width in elements
    uint32_t micro_h_elem; // 256B microblock height in elements
    uint32_t micro_d_elem; // 256B microblock depth in slices
    uint32_t tail_max_w;   // first-tail-mip max width
    uint32_t tail_max_h;   // first-tail-mip max height
    uint32_t max_tail_mips;
    uint32_t swizzle_mode; // normalized 0x100 / 0x102 / 0x105 / 0x10a
    bool is_thick_3d;
};

// D3D12 small-resource placement (D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT = 4 KiB):
// When a 2D single-sampled non-RT/non-DS texture requests layout == UNKNOWN (0) and alignment == 0x1000, the console
// uses 4 KiB tiling (SW_4KB_S) iff mip 0 aligned to a 4 KiB tile grid fits in <= 64 KiB (16 tiles of 4 KiB) across
// all array slices (matching grcDevice_GetXgResourceAllocationInfo 0x140343e80..0x140344155 and ttdb_graphics.ttpf).
bool fits_small_4k_placement(const D3D12ResourceDesc& desc, const FormatMetrics& fm) noexcept {
    if (desc.dimension != 3u || desc.layout != kXgLayoutDefault || desc.alignment != 0x1000u)
        return false;
    if (desc.sample_desc.count > 1u || (desc.flags & 3u) != 0u)
        return false;
    const uint32_t log = log2_bpe(fm.bytes_per_element);
    if (log > 4u || desc.width == 0 || desc.height == 0)
        return false;
    const uint32_t tw = 1u << (6u - (log / 2u));
    const uint32_t th = 1u << (6u - ((log + 1u) / 2u));
    const uint32_t ew = static_cast<uint32_t>((desc.width + fm.block_width - 1u) / fm.block_width);
    const uint32_t eh = (desc.height + fm.block_height - 1u) / fm.block_height;
    const uint64_t pw = align_up32(ew, tw);
    const uint64_t ph = align_up32(eh, th);
    const uint64_t slices = desc.depth_or_array_size ? desc.depth_or_array_size : 1u;
    return pw * ph * fm.bytes_per_element * slices <= 0x10000ull;
}

uint32_t suggest_swizzle_mode(const D3D12ResourceDesc& desc, uint32_t flags) noexcept {
    // Per xg_xs.h:660, extension layouts (0x100..0x11f) and ROW_MAJOR (1) are ignored by XGSuggestSwizzleMode;
    // XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE (2) indicates a reserved/tiled resource (64KB_D).
    if (desc.dimension == 1u || desc.dimension == 2u)
        return kXgLayoutLinear;
    if (desc.layout == kXgLayout64kbUndefined)
        return kXgLayout64kbD;
    if (desc.dimension == 4u)
        return kXgLayout4kbS; // Q24: 0x1403440f7 fills 0x105 for default 3D
    if (flags == kXgSuggestSwizzleFlagOptimizeForMemoryFootprint && (desc.flags & 0x400000u) == 0u)
        return kXgLayout4kbS;
    if (fits_small_4k_placement(desc, format_metrics(desc.format)))
        return kXgLayout4kbS;
    // Non-XOR retail host default (xg_xs.dll suggests 4KB_S for 2D SRV and 64KB_R_X/64KB_Z_X for RT/UAV/DS;
    // XOR modes are not implemented in detile.comp, so non-small non-memory-opt 2D defaults to 64KB_D).
    return kXgLayout64kbD;
}

uint32_t validate_and_resolve_swizzle(const D3D12ResourceDesc& desc, const FormatMetrics& fm, uint64_t caller_rip) {
    if (desc.dimension == 2u) { // 1D: GFX10 Rsrc1d mask only allows SW_LINEAR (no 256B_D / 4KB_S / 64KB_D)
        if (desc.layout == kXgLayoutLinear || desc.layout == kXgLayoutRowMajor || desc.layout == kXgLayoutDefault)
            return kXgLayoutLinear;
        stop_xg_unverified("1d_tiled_swizzle",
                           "1D texture tiled swizzle mode (GFX10 only supports SW_LINEAR for 1D non-render)",
                           desc.layout, caller_rip);
    }
    if (desc.dimension == 4u) { // 3D: GFX10 Rsrc3d mask allows SW_LINEAR and SW_4KB_S (rejects SW_64KB_D / SW_256B_D)
        if (desc.layout == kXgLayoutLinear || desc.layout == kXgLayoutRowMajor)
            return kXgLayoutLinear;
        if (desc.layout == kXgLayout4kbS || desc.layout == kXgLayoutDefault)
            return kXgLayout4kbS;
        stop_xg_unverified("3d_unsupported_swizzle",
                           "3D texture unsupported swizzle layout mode (only 0x100 linear and 0x105 4KB_S supported)",
                           desc.layout, caller_rip);
    }
    // 2D / 2DArray / Cube
    if (desc.layout == kXgLayoutLinear || desc.layout == kXgLayoutRowMajor)
        return kXgLayoutLinear;
    if (desc.layout == kXgLayout256bD)
        return kXgLayout256bD;
    if (desc.layout == kXgLayout4kbS)
        return kXgLayout4kbS;
    if (desc.layout == kXgLayout64kbS)
        return kXgLayout64kbS;
    if (desc.layout == kXgLayoutDefault && fits_small_4k_placement(desc, fm))
        return kXgLayout4kbS;
    if (desc.layout == kXgLayout64kbD || desc.layout == kXgLayout64kbUndefined || desc.layout == kXgLayoutDefault)
        return kXgLayout64kbD;
    stop_xg_unverified("unsupported_swizzle", "unsupported swizzle layout mode", desc.layout, caller_rip);
}

TileDims compute_tile_dims(uint32_t dimension, uint32_t mode, uint32_t bpe, uint64_t caller_rip) {
    const uint32_t log = log2_bpe(bpe);
    if (log > 4u)
        stop_xg_unverified("unsupported_bpe", "unsupported bytes-per-element", bpe, caller_rip);

    if (mode == kXgLayoutLinear)
        return {256u / bpe, 1u, 1u, 256u, 256u, 1u, 1u, 1u, 0u, 0u, 0u, kXgLayoutLinear, false};

    if (dimension == 4u) {
        if (mode == kXgLayout4kbS) {
            const uint32_t bw = kTile3d4kW[log];
            const uint32_t bh = kTile3d4kH[log];
            const uint32_t bd = kTile3d4kD[log];
            // Thick 4KB (log2BlkSize=12, 12%3==0): tail max halves height, max_tail_mips = 5.
            return {bw, bh,      bd, 4096u,         4096u, kMicro3dW[log], kMicro3dH[log], kMicro3dD[log],
                    bw, bh >> 1, 5u, kXgLayout4kbS, true};
        }
        stop_xg_unverified("unverified_3d_swizzle", "unverified 3D tile swizzle mode", mode, caller_rip);
    }

    if (mode == kXgLayout256bD) {
        const uint32_t bw = kMicro2dW[log];
        const uint32_t bh = kMicro2dH[log];
        return {bw, bh, 1u, 256u, 256u, bw, bh, 1u, 0u, 0u, 0u, kXgLayout256bD, false};
    }

    if (mode == kXgLayout4kbS) {
        const uint32_t bw = 1u << (6u - (log / 2u));
        const uint32_t bh = 1u << (6u - ((log + 1u) / 2u));
        return {bw, bh, 1u, 4096u, 4096u, kMicro2dW[log], kMicro2dH[log], 1u, bw >> 1, bh, 8u, kXgLayout4kbS, false};
    }

    if (mode == kXgLayout64kbD || mode == kXgLayout64kbS) { // the same block and tail; another equation
        const uint32_t bw = 1u << (8u - (log / 2u));
        const uint32_t bh = 1u << (8u - ((log + 1u) / 2u));
        return {bw, bh, 1u, 65536u, 65536u, kMicro2dW[log], kMicro2dH[log], 1u, bw >> 1, bh, 12u, mode, false};
    }

    stop_xg_unverified("unverified_tile_swizzle", "unverified tile swizzle mode", mode, caller_rip);
}

inline const SwizzleLut2D& select_lut_2d(uint32_t mode, uint32_t log_bpe) noexcept {
    if (mode == kXgLayout4kbS)
        return kLut4k[log_bpe];
    if (mode == kXgLayout256bD)
        return kLut256b[log_bpe];
    if (mode == kXgLayout64kbS)
        return kLut64kS[log_bpe];
    return kLut64k[log_bpe];
}

enum class TexelAddrKind : uint8_t {
    Tiled2D = 0,
    Linear = 1,
    Tiled3D = 2,
};

struct FastMipAddr {
    uint64_t base_offset = 0;        // ml.offset_bytes (linear) or mip_macro_off[mip] (tiled)
    const uint16_t* lut_x = nullptr; // pre-offset by tail_origins[mip].tile_x
    const uint16_t* lut_y = nullptr; // pre-offset by tail_origins[mip].tile_y
    uint32_t pitch_or_tiles_x = 0;   // ml.pitch_bytes (linear) or max(1u, padded_width >> tile_w_shift) (tiled)
    uint32_t max_z = 1;              // is_3d ? max(1u, volume_depth >> mip) : array_slices
};
static_assert(sizeof(FastMipAddr) == 32u);

// Precomputed division-free, cache-hot addressing state for GetTexelElementOffsetBytes.
// Placed first in ComputedTexture so vtable + ref_count + fast header + mip 0 share the first cache lines.
struct FastTexelAddr {
    uint64_t slice_stride = 0; // array_slice_stride (linear), slice_size_bytes (2D), z_group_stride (3D)
    const uint16_t* lut_x = nullptr;
    const uint16_t* lut_y = nullptr;
    const uint16_t* lut_z = nullptr;
    uint32_t mip_levels = 1;
    uint32_t tile_w_mask = 0;
    uint32_t tile_h_mask = 0;
    uint32_t tile_d_mask = 0;
    uint8_t tile_w_shift = 0;
    uint8_t tile_h_shift = 0;
    uint8_t tile_d_shift = 0;
    uint8_t tile_bytes_shift = 0;
    uint8_t elem_bytes_shift = 0;
    TexelAddrKind kind = TexelAddrKind::Tiled2D;
    FastMipAddr mips[16]{};
    const uint16_t* lut_z_mip[16]{}; // pre-offset by tail_origins[mip].tile_z (3D thick only)
};

struct ComputedTexture {
    FastTexelAddr fast{};
    D3D12ResourceDesc desc{};
    FormatMetrics fmt{};
    uint32_t log_bpe = 0;
    TileDims td{};
    uint32_t mip_levels = 1;
    uint32_t array_slices = 1; // for 1D/2D arrays & cubes; 1 for 3D
    uint32_t volume_depth = 1; // mip-0 depth for 3D; 1 for 1D/2D
    bool is_3d = false;
    bool is_tiled_resource = false;

    // For thick 3D multi-mip addressing: stride between consecutive Z-macroblock groups (slice_size * block_d),
    // and per-mip macroblock offset within one Z-macroblock group.
    uint64_t z_group_stride = 0;
    uint64_t mip_macro_off[16]{};

    XgResourceLayout layout{};
    uint32_t tiles_per_slice = 0;
    uint32_t total_tiles = 0;
    XgPackedMipInfo packed_info{};
    XgTileShape tile_shape{};
    XgSubresourceTiling slice0_tilings[16]{};

    // Kept strictly separate from XgMipLayout's macroblock range [offset_bytes, offset_bytes + size_bytes).
    XgMipTailOrigin tail_origins[16]{};
};

inline bool is_pow2_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

void populate_fast_texel_addr(ComputedTexture& ct, uint64_t caller_rip) {
    assert(is_pow2_u32(ct.fmt.bytes_per_element));
    assert(is_pow2_u32(ct.td.tile_w_elem) && is_pow2_u32(ct.td.tile_h_elem) && is_pow2_u32(ct.td.tile_d_elem) &&
           is_pow2_u32(ct.td.tile_bytes));
    if (!is_pow2_u32(ct.fmt.bytes_per_element) || !is_pow2_u32(ct.td.tile_w_elem) || !is_pow2_u32(ct.td.tile_h_elem) ||
        !is_pow2_u32(ct.td.tile_d_elem) || !is_pow2_u32(ct.td.tile_bytes)) {
        stop_xg_unverified("non_pow2_tile", "non-power-of-two tile/element geometry", ct.td.tile_bytes, caller_rip);
    }

    auto& f = ct.fast;
    const auto& plane = ct.layout.plane[0];
    f.mip_levels = ct.mip_levels;
    f.elem_bytes_shift = static_cast<uint8_t>(ct.log_bpe);
    f.tile_w_shift = static_cast<uint8_t>(__builtin_ctz(ct.td.tile_w_elem));
    f.tile_h_shift = static_cast<uint8_t>(__builtin_ctz(ct.td.tile_h_elem));
    f.tile_d_shift = static_cast<uint8_t>(__builtin_ctz(ct.td.tile_d_elem));
    f.tile_bytes_shift = static_cast<uint8_t>(__builtin_ctz(ct.td.tile_bytes));
    f.tile_w_mask = ct.td.tile_w_elem - 1u;
    f.tile_h_mask = ct.td.tile_h_elem - 1u;
    f.tile_d_mask = ct.td.tile_d_elem - 1u;

    if (ct.td.swizzle_mode == kXgLayoutLinear) {
        f.kind = TexelAddrKind::Linear;
        f.slice_stride = plane.array_slice_stride;
        f.lut_x = nullptr;
        f.lut_y = nullptr;
        f.lut_z = nullptr;
    } else if (ct.td.is_thick_3d) {
        f.kind = TexelAddrKind::Tiled3D;
        f.slice_stride = ct.z_group_stride;
        const auto& lut = kLut4k3d[ct.log_bpe];
        f.lut_x = lut.x.data();
        f.lut_y = lut.y.data();
        f.lut_z = lut.z.data();
    } else {
        f.kind = TexelAddrKind::Tiled2D;
        f.slice_stride = plane.slice_size_bytes;
        const auto& lut = select_lut_2d(ct.td.swizzle_mode, ct.log_bpe);
        f.lut_x = lut.x.data();
        f.lut_y = lut.y.data();
        f.lut_z = nullptr;
    }

    for (uint32_t m = 0; m < ct.mip_levels; ++m) {
        const auto& ml = plane.mip_layout[m];
        const auto& orig = ct.tail_origins[m];
        auto& fm = f.mips[m];
        fm.max_z = ct.is_3d ? std::max(1u, ct.volume_depth >> m) : ct.array_slices;
        if (f.kind == TexelAddrKind::Linear) {
            fm.base_offset = ml.offset_bytes;
            fm.lut_x = nullptr;
            fm.lut_y = nullptr;
            fm.pitch_or_tiles_x = ml.pitch_bytes;
            f.lut_z_mip[m] = nullptr;
        } else {
            fm.base_offset = ct.mip_macro_off[m];
            fm.lut_x = f.lut_x + orig.tile_x;
            fm.lut_y = f.lut_y + orig.tile_y;
            fm.pitch_or_tiles_x = std::max(1u, ml.padded_width >> f.tile_w_shift);
            f.lut_z_mip[m] = f.lut_z ? (f.lut_z + orig.tile_z) : nullptr;
        }
    }
}

ComputedTexture build_texture_layout_impl(const D3D12ResourceDesc& in_desc, uint64_t caller_rip) {
    if (in_desc.dimension != 2u && in_desc.dimension != 3u && in_desc.dimension != 4u)
        stop_xg_unverified("unsupported_dimension", "unsupported resource dimension", in_desc.dimension, caller_rip);
    if (in_desc.sample_desc.count > 1u) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "xg_layout: the layout of a multisampled texture (format %u, %llux%u, %u samples) was asked for: "
                      "the console's swizzle for it is unknown (q24), so the layer never reads or writes its bytes "
                      "raw",
                      in_desc.format, static_cast<unsigned long long>(in_desc.width), in_desc.height,
                      in_desc.sample_desc.count);
        stop_loudly_reason("xg_layout", "msaa_layout", buf, caller_rip);
    }
    if (in_desc.dimension == 2u && in_desc.height != 1u)
        stop_xg_unverified("1d_height", "1D texture with height != 1", in_desc.height, caller_rip);
    if (in_desc.width == 0 || in_desc.height == 0 || in_desc.width > 65536u || in_desc.height > 65536u)
        stop_xg_unverified("invalid_dimensions", "invalid texture dimensions", static_cast<uint32_t>(in_desc.width),
                           caller_rip);

    const uint32_t raw_depth_or_array = (in_desc.depth_or_array_size == 0) ? 1u : in_desc.depth_or_array_size;
    if (raw_depth_or_array > 2048u)
        stop_xg_unverified("depth_or_array_limit", "DepthOrArraySize exceeds limit", raw_depth_or_array, caller_rip);

    FormatMetrics fm = format_metrics(in_desc.format);
    if (fm.bytes_per_element == 0)
        stop_xg_unverified("unknown_dxgi_format", "unknown or unverified DXGI format", in_desc.format, caller_rip);

    const uint32_t mode = validate_and_resolve_swizzle(in_desc, fm, caller_rip);
    const TileDims td = compute_tile_dims(in_desc.dimension, mode, fm.bytes_per_element, caller_rip);

    ComputedTexture ct{};
    std::memset(&ct.layout, 0, sizeof(ct.layout));
    ct.desc = in_desc;
    ct.fmt = fm;
    ct.log_bpe = log2_bpe(fm.bytes_per_element);
    ct.td = td;
    ct.is_3d = (in_desc.dimension == 4u);
    ct.is_tiled_resource = (in_desc.layout == kXgLayout64kbUndefined);
    ct.array_slices = ct.is_3d ? 1u : raw_depth_or_array;
    ct.volume_depth = ct.is_3d ? raw_depth_or_array : 1u;

    const uint32_t raw_swizzle = mode & 0x1Fu;
    const uint32_t w0 = static_cast<uint32_t>(in_desc.width);
    const uint32_t h0 = in_desc.height;
    const uint32_t d0 = ct.volume_depth;

    uint32_t max_dim = std::max(w0, h0);
    if (ct.is_3d)
        max_dim = std::max(max_dim, d0);
    uint32_t max_mips = 1u;
    for (uint32_t m = max_dim; m > 1u; m >>= 1)
        ++max_mips;

    uint32_t mips = (in_desc.mip_levels == 0) ? max_mips : in_desc.mip_levels;
    if (mips > max_mips || mips > 15u)
        stop_xg_unverified("mip_levels_range", "mip_levels exceeds texture dimensions or 15-mip table", mips,
                           caller_rip);
    ct.mip_levels = mips;

    ct.tile_shape.width_in_texels = td.tile_w_elem * fm.block_width;
    ct.tile_shape.height_in_texels = td.tile_h_elem * fm.block_height;
    ct.tile_shape.depth_in_texels = td.tile_d_elem;

    ct.layout.mip_levels = mips;
    ct.layout.planes = 1u;
    ct.layout.dimension = in_desc.dimension;

    auto& plane = ct.layout.plane[0];
    plane.usage = kXgPlaneUsageDefault;
    plane.base_offset_bytes = 0u;
    plane.base_alignment_bytes = td.base_align;
    plane.bytes_per_element = fm.bytes_per_element;

    const uint32_t ew0 = (w0 + fm.block_width - 1u) / fm.block_width;
    const uint32_t eh0 = (h0 + fm.block_height - 1u) / fm.block_height;

    // ---------------------------------------------------------------- Linear (0x100, ADDR_SW_LINEAR)
    // Matches AMD GFX10.3 Gfx10Lib::HwlComputeSurfaceInfoLinear and GDK xg_xs.dll:
    //   - 256-byte row pitch alignment
    //   - multi-mip chains stored smallest-to-largest (mip N-1 at offset 0, ..., mip 0 last)
    //   - slice-major across array slices / 3D depth slices (surfSize = sliceSize * numSlices)
    if (mode == kXgLayoutLinear) {
        uint64_t cur = 0;
        const uint32_t num_slices = ct.is_3d ? d0 : ct.array_slices;
        for (int mip = static_cast<int>(mips) - 1; mip >= 0; --mip) {
            const uint32_t umip = static_cast<uint32_t>(mip);
            const uint32_t addr_ew = std::max(1u, (ew0 + (1u << umip) - 1u) >> umip);
            const uint32_t addr_eh = std::max(1u, (eh0 + (1u << umip) - 1u) >> umip);
            const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, umip);
            const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, umip);
            const uint32_t ed = ct.is_3d ? std::max(1u, d0 >> umip) : ct.array_slices;
            const uint32_t pitch =
                static_cast<uint32_t>(align_up(static_cast<uint64_t>(addr_ew) * fm.bytes_per_element, 256u));
            const uint32_t pad_w_elem = pitch / fm.bytes_per_element;
            const uint64_t mip_slice_sz = static_cast<uint64_t>(pitch) * addr_eh;

            auto& ml = plane.mip_layout[umip];
            ml.size_bytes = ct.is_3d ? (static_cast<uint64_t>(d0) * mip_slice_sz) : mip_slice_sz;
            ml.offset_bytes = cur;
            ml.slice_2d_size_bytes = mip_slice_sz;
            ml.pitch_pixels = pad_w_elem * fm.block_width;
            ml.pitch_bytes = pitch;
            ml.alignment_bytes = 256u;
            ml.padded_width = pad_w_elem;
            ml.padded_height = addr_eh;
            ml.padded_depth = num_slices;
            ml.width_elements = vis_ew;
            ml.height_elements = vis_eh;
            ml.width_pixels = std::max(1u, w0 >> umip);
            ml.height_pixels = std::max(1u, h0 >> umip);
            ml.depth_or_slices = ed;
            ml.sample_count = 1u;
            ml.swizzle_mode = raw_swizzle;
            ml.slice_depth_elements = 1u;
            ml.is_mip_tail = 0u;

            ct.mip_macro_off[umip] = cur;
            cur += mip_slice_sz;
        }
        plane.slice_size_bytes = cur;
        plane.size_bytes = cur * num_slices;
        plane.standard_mip_count = mips;
        plane.mip_tail_mip_count = 0u;
        ct.z_group_stride = cur;
        ct.layout.size_bytes = plane.size_bytes;
        ct.layout.base_alignment_bytes = 256u;
        plane.base_alignment_bytes = 256u;
        ct.packed_info.num_standard_mips = static_cast<uint8_t>(mips);
        ct.packed_info.num_packed_mips = 0;
        return ct;
    }

    // ---------------------------------------------------------------- Micro-tiled 2D (0x102, ADDR_SW_256B_D)
    // Matches AMD GFX10.3 Gfx10Lib::ComputeSurfaceInfoMicroTiled and GDK xg_xs.dll:
    //   - no mip tail, smallest-to-largest mip order, each mip aligned to (blockWidth, blockHeight), slice-major
    if (mode == kXgLayout256bD) {
        uint64_t cur = 0;
        for (int mip = static_cast<int>(mips) - 1; mip >= 0; --mip) {
            const uint32_t umip = static_cast<uint32_t>(mip);
            const uint32_t addr_ew = std::max(1u, (ew0 + (1u << umip) - 1u) >> umip);
            const uint32_t addr_eh = std::max(1u, (eh0 + (1u << umip) - 1u) >> umip);
            const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, umip);
            const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, umip);
            const uint32_t pw = align_up32(addr_ew, td.tile_w_elem);
            const uint32_t ph = align_up32(addr_eh, td.tile_h_elem);
            const uint64_t mip_sz = static_cast<uint64_t>(pw) * ph * fm.bytes_per_element;

            auto& ml = plane.mip_layout[umip];
            ml.size_bytes = mip_sz;
            ml.offset_bytes = cur;
            ml.slice_2d_size_bytes = mip_sz;
            ml.pitch_pixels = pw * fm.block_width;
            ml.pitch_bytes = pw * fm.bytes_per_element;
            ml.alignment_bytes = 256u;
            ml.padded_width = pw;
            ml.padded_height = ph;
            ml.padded_depth = ct.array_slices;
            ml.width_elements = vis_ew;
            ml.height_elements = vis_eh;
            ml.width_pixels = std::max(1u, w0 >> umip);
            ml.height_pixels = std::max(1u, h0 >> umip);
            ml.depth_or_slices = ct.array_slices;
            ml.sample_count = 1u;
            ml.swizzle_mode = raw_swizzle;
            ml.slice_depth_elements = 1u;
            ml.is_mip_tail = 0u;

            ct.mip_macro_off[umip] = cur;
            cur += mip_sz;
        }
        plane.slice_size_bytes = cur;
        plane.size_bytes = cur * ct.array_slices;
        plane.standard_mip_count = mips;
        plane.mip_tail_mip_count = 0u;
        ct.layout.size_bytes = plane.size_bytes;
        ct.layout.base_alignment_bytes = td.base_align;
        ct.packed_info.num_standard_mips = static_cast<uint8_t>(mips);
        ct.packed_info.num_packed_mips = 0;
        return ct;
    }

    // ---------------------------------------------------------------- Macro-tiled (SW_4KB_S 2D/3D, SW_64KB_D/S 2D)
    // Matches AMD GFX10.3 Gfx10Lib::ComputeSurfaceInfoMacroTiled and GDK xg_xs.dll:
    //   - Packed tail occupies macroblock 0 [0, tile_bytes) when mips > 1 and a mip fits in
    //     (tail_max_w x tail_max_h) with remaining mips <= max_tail_mips.
    //   - Standard mips follow smallest-first from (first_tail - 1) down to 0.
    //   - Packed tail pitch & height start at (tail_max_w, tail_max_h) and halve down to (micro_w, micro_h).
    //   - 2D arrays & cubemaps are slice-major (slice_size_bytes * slice + mip_macro_off).
    //   - Thick 3D groups slices in blocks of block_d with slice_size_bytes = z_group_stride = mip_chain_slice_size *
    //   block_d.
    uint32_t first_tail = mips;
    for (uint32_t mip = 0; mip < mips; ++mip) {
        const uint32_t ew = std::max(1u, (ew0 + (1u << mip) - 1u) >> mip);
        const uint32_t eh = std::max(1u, (eh0 + (1u << mip) - 1u) >> mip);
        if (mips > 1u && ew <= td.tail_max_w && eh <= td.tail_max_h && (mips - mip) <= td.max_tail_mips) {
            first_tail = mip;
            break;
        }
    }

    const bool has_tail = (first_tail < mips);
    const uint32_t num_std = first_tail;
    const uint32_t num_packed = mips - first_tail;
    plane.standard_mip_count = num_std;
    plane.mip_tail_mip_count = num_packed;

    if (td.is_thick_3d) {
        const uint32_t aligned_d0 = align_up32(d0, td.tile_d_elem);
        uint64_t mip_chain_slice_size = has_tail ? (td.tile_bytes / td.tile_d_elem) : 0u;
        uint64_t macro_off = has_tail ? td.tile_bytes : 0u;

        for (int mip = static_cast<int>(num_std) - 1; mip >= 0; --mip) {
            const uint32_t umip = static_cast<uint32_t>(mip);
            const uint32_t addr_ew = std::max(1u, (ew0 + (1u << umip) - 1u) >> umip);
            const uint32_t addr_eh = std::max(1u, (eh0 + (1u << umip) - 1u) >> umip);
            const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, umip);
            const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, umip);
            const uint32_t ed = std::max(1u, d0 >> umip);
            const uint32_t pad_d = align_up32(ed, td.tile_d_elem);

            const uint32_t pw = align_up32(addr_ew, td.tile_w_elem);
            const uint32_t ph = align_up32(addr_eh, td.tile_h_elem);
            const uint64_t slice_2d = static_cast<uint64_t>(pw) * ph * fm.bytes_per_element;
            const uint64_t blk_slice_bytes = slice_2d * td.tile_d_elem;

            auto& ml = plane.mip_layout[umip];
            ml.size_bytes = static_cast<uint64_t>(pad_d) * slice_2d;
            ml.offset_bytes = macro_off;
            ml.slice_2d_size_bytes = slice_2d;
            ml.pitch_pixels = pw * fm.block_width;
            ml.pitch_bytes = pw * fm.bytes_per_element;
            ml.alignment_bytes = td.tile_bytes;
            ml.padded_width = pw;
            ml.padded_height = ph;
            ml.padded_depth = pad_d;
            ml.width_elements = vis_ew;
            ml.height_elements = vis_eh;
            ml.width_pixels = std::max(1u, w0 >> umip);
            ml.height_pixels = std::max(1u, h0 >> umip);
            ml.depth_or_slices = ed;
            ml.sample_count = 1u;
            ml.swizzle_mode = raw_swizzle;
            ml.slice_depth_elements = td.tile_d_elem;
            ml.is_mip_tail = 0u;

            ct.mip_macro_off[umip] = macro_off;
            ct.tail_origins[umip] = {false, 0u, 0u, 0u, 0u};

            mip_chain_slice_size += slice_2d;
            macro_off += blk_slice_bytes;
        }

        ct.z_group_stride = mip_chain_slice_size * td.tile_d_elem;

        uint32_t tail_pitch = td.tail_max_w;
        uint32_t tail_height = td.tail_max_h;
        const uint64_t tail_s2d = td.tile_bytes / td.tile_d_elem;
        const auto& lut3d = kLut4k3d[ct.log_bpe];
        for (uint32_t mip = first_tail; mip < mips; ++mip) {
            const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, mip);
            const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, mip);
            const uint32_t ed = std::max(1u, d0 >> mip);
            const uint32_t pad_d = align_up32(ed, td.micro_d_elem);

            const uint32_t entry = (td.max_tail_mips - 1u) - (mip - first_tail);
            const uint32_t slot_idx = (entry > 6u) ? (16u << entry) : (entry << 8u);
            uint32_t bx = 0;
            uint32_t by = 0;
            for (uint32_t bit = 0; bit < 6u; ++bit) {
                bx |= ((slot_idx >> (9u + 2u * bit)) & 1u) << bit;
                by |= ((slot_idx >> (8u + 2u * bit)) & 1u) << bit;
            }
            const uint32_t tile_x = bx * td.micro_w_elem;
            const uint32_t tile_y = by * td.micro_h_elem;
            const uint32_t in_tile_off = static_cast<uint32_t>(lut3d.x[tile_x]) + lut3d.y[tile_y];

            ct.tail_origins[mip] = {true, tile_x, tile_y, 0u, in_tile_off};
            ct.mip_macro_off[mip] = 0u;

            auto& ml = plane.mip_layout[mip];
            ml.size_bytes = static_cast<uint64_t>(pad_d) * tail_s2d;
            ml.offset_bytes = 0u; // 3D mip tail uses MipTailOffsetElements (xg_xs.h:509)
            ml.slice_2d_size_bytes = tail_s2d;
            ml.pitch_pixels = tail_pitch * fm.block_width;
            ml.pitch_bytes = tail_pitch * fm.bytes_per_element;
            ml.alignment_bytes = 256u;
            ml.padded_width = tail_pitch;
            ml.padded_height = tail_height;
            ml.padded_depth = pad_d;
            ml.width_elements = vis_ew;
            ml.height_elements = vis_eh;
            ml.width_pixels = std::max(1u, w0 >> mip);
            ml.height_pixels = std::max(1u, h0 >> mip);
            ml.depth_or_slices = ed;
            ml.sample_count = 1u;
            ml.swizzle_mode = raw_swizzle;
            ml.slice_depth_elements = td.tile_d_elem;
            ml.is_mip_tail = 1u;
            ml.mip_tail_offset_elements_x = tile_x;
            ml.mip_tail_offset_elements_y = tile_y;
            ml.mip_tail_offset_elements_z = 0u;

            tail_pitch = std::max(tail_pitch >> 1, td.micro_w_elem);
            tail_height = std::max(tail_height >> 1, td.micro_h_elem);
        }

        plane.size_bytes = mip_chain_slice_size * aligned_d0;
        plane.slice_size_bytes = ct.z_group_stride;
        ct.layout.size_bytes = plane.size_bytes;
        ct.layout.base_alignment_bytes = td.base_align;
        ct.packed_info.num_standard_mips = static_cast<uint8_t>(num_std);
        ct.packed_info.num_packed_mips = static_cast<uint8_t>(num_packed);
        ct.packed_info.num_tiles_for_packed_mips = has_tail ? 1u : 0u;
        return ct;
    }

    // Thin 2D / 2DArray / Cube macro-tiled (SW_4KB_S, SW_64KB_S, or SW_64KB_D)
    uint32_t next_tile = has_tail ? 1u : 0u;
    for (int mip = static_cast<int>(num_std) - 1; mip >= 0; --mip) {
        const uint32_t umip = static_cast<uint32_t>(mip);
        const uint32_t addr_ew = std::max(1u, (ew0 + (1u << umip) - 1u) >> umip);
        const uint32_t addr_eh = std::max(1u, (eh0 + (1u << umip) - 1u) >> umip);
        const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, umip);
        const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, umip);

        const uint32_t wt = (addr_ew + td.tile_w_elem - 1u) / td.tile_w_elem;
        const uint32_t ht = (addr_eh + td.tile_h_elem - 1u) / td.tile_h_elem;
        const uint32_t tiles = wt * ht;

        ct.slice0_tilings[umip].width_in_tiles = wt;
        ct.slice0_tilings[umip].height_in_tiles = static_cast<uint16_t>(ht);
        ct.slice0_tilings[umip].depth_in_tiles = 1u;
        ct.slice0_tilings[umip].start_tile_index_in_overall_res = next_tile;

        const uint32_t padded_w = wt * td.tile_w_elem;
        const uint32_t padded_h = ht * td.tile_h_elem;
        const uint64_t mip_sz = static_cast<uint64_t>(tiles) * td.tile_bytes;
        const uint64_t mip_off = static_cast<uint64_t>(next_tile) * td.tile_bytes;

        auto& ml = plane.mip_layout[umip];
        ml.size_bytes = mip_sz;
        ml.offset_bytes = mip_off;
        ml.slice_2d_size_bytes = mip_sz;
        ml.pitch_pixels = padded_w * fm.block_width;
        ml.pitch_bytes = padded_w * fm.bytes_per_element;
        ml.alignment_bytes = td.tile_bytes;
        ml.padded_width = padded_w;
        ml.padded_height = padded_h;
        ml.padded_depth = ct.array_slices;
        ml.width_elements = vis_ew;
        ml.height_elements = vis_eh;
        ml.width_pixels = std::max(1u, w0 >> umip);
        ml.height_pixels = std::max(1u, h0 >> umip);
        ml.depth_or_slices = ct.array_slices;
        ml.sample_count = 1u;
        ml.swizzle_mode = raw_swizzle;
        ml.slice_depth_elements = 1u;
        ml.is_mip_tail = 0u;

        ct.mip_macro_off[umip] = mip_off;
        ct.tail_origins[umip] = {false, 0u, 0u, 0u, 0u};
        next_tile += tiles;
    }

    // Packed tail mips (2D): share macroblock 0 [0, tile_bytes) (ct.mip_macro_off[mip] = 0),
    // while XG_MIPLEVEL_LAYOUT reports each mip's exact in-tile offset (OffsetBytes = moff),
    // padded mip size (SizeBytes = Slice2DSizeBytes = tail_pitch * tail_height * bpe),
    // 256B alignment, and MipTailOffsetElements{X,Y} (matching GDK xg_xs.dll).
    uint32_t tail_pitch = td.tail_max_w;
    uint32_t tail_height = td.tail_max_h;
    for (uint32_t mip = first_tail; mip < mips; ++mip) {
        const uint32_t vis_ew = visible_mip_elements(w0, fm.block_width, mip);
        const uint32_t vis_eh = visible_mip_elements(h0, fm.block_height, mip);

        const uint32_t entry = (td.max_tail_mips - 1u) - (mip - first_tail);
        const uint32_t moff = (entry > 6u) ? (16u << entry) : (entry << 8u);
        uint32_t bx = 0;
        uint32_t by = 0;
        for (uint32_t bit = 0; bit < 6u; ++bit) {
            bx |= ((moff >> (9u + 2u * bit)) & 1u) << bit;
            by |= ((moff >> (8u + 2u * bit)) & 1u) << bit;
        }
        const uint32_t tile_x = bx * td.micro_w_elem;
        const uint32_t tile_y = by * td.micro_h_elem;

        ct.tail_origins[mip] = {true, tile_x, tile_y, 0u, moff};
        ct.mip_macro_off[mip] = 0u;

        const uint64_t tail_mip_sz = static_cast<uint64_t>(tail_pitch) * tail_height * fm.bytes_per_element;
        auto& ml = plane.mip_layout[mip];
        ml.size_bytes = tail_mip_sz;
        ml.offset_bytes = moff;
        ml.slice_2d_size_bytes = tail_mip_sz;
        ml.pitch_pixels = tail_pitch * fm.block_width;
        ml.pitch_bytes = tail_pitch * fm.bytes_per_element;
        ml.alignment_bytes = 256u;
        ml.padded_width = tail_pitch;
        ml.padded_height = tail_height;
        ml.padded_depth = ct.array_slices;
        ml.width_elements = vis_ew;
        ml.height_elements = vis_eh;
        ml.width_pixels = std::max(1u, w0 >> mip);
        ml.height_pixels = std::max(1u, h0 >> mip);
        ml.depth_or_slices = ct.array_slices;
        ml.sample_count = 1u;
        ml.swizzle_mode = raw_swizzle;
        ml.slice_depth_elements = 1u;
        ml.is_mip_tail = 1u;
        ml.mip_tail_offset_elements_x = tile_x;
        ml.mip_tail_offset_elements_y = tile_y;
        ml.mip_tail_offset_elements_z = 0u;

        tail_pitch = std::max(tail_pitch >> 1, td.micro_w_elem);
        tail_height = std::max(tail_height >> 1, td.micro_h_elem);
    }

    ct.tiles_per_slice = next_tile;
    ct.total_tiles = next_tile * ct.array_slices;
    ct.packed_info.num_standard_mips = static_cast<uint8_t>(num_std);
    ct.packed_info.num_packed_mips = static_cast<uint8_t>(num_packed);
    ct.packed_info.num_tiles_for_packed_mips = has_tail ? 1u : 0u;
    ct.packed_info.start_tile_index_in_overall_res = 0u;

    plane.slice_size_bytes = static_cast<uint64_t>(next_tile) * td.tile_bytes;
    plane.size_bytes = plane.slice_size_bytes * ct.array_slices;
    ct.layout.size_bytes = plane.size_bytes;
    ct.layout.base_alignment_bytes = td.base_align;
    return ct;
}

ComputedTexture build_texture_layout(const D3D12ResourceDesc& in_desc, uint64_t caller_rip) {
    ComputedTexture ct = build_texture_layout_impl(in_desc, caller_rip);
    populate_fast_texel_addr(ct, caller_rip);
    return ct;
}

__attribute__((always_inline)) inline uint64_t texel_offset_bytes_fast(const FastTexelAddr& f, const FastMipAddr& fm,
                                                                       uint32_t mip, uint32_t x_elem, uint32_t y_elem,
                                                                       uint32_t z_or_slice) noexcept {
    if (__builtin_expect(f.kind == TexelAddrKind::Tiled2D, 1)) {
        const uint32_t tx = x_elem >> f.tile_w_shift;
        const uint32_t ty = y_elem >> f.tile_h_shift;
        const uint32_t xx = x_elem & f.tile_w_mask;
        const uint32_t yy = y_elem & f.tile_h_mask;
        const uint64_t tile_idx = static_cast<uint64_t>(ty) * fm.pitch_or_tiles_x + tx;
        const uint32_t in_tile = static_cast<uint32_t>(fm.lut_x[xx]) + fm.lut_y[yy];
        return static_cast<uint64_t>(z_or_slice) * f.slice_stride + fm.base_offset + (tile_idx << f.tile_bytes_shift) +
               in_tile;
    }
    if (f.kind == TexelAddrKind::Linear) {
        return static_cast<uint64_t>(z_or_slice) * f.slice_stride + fm.base_offset +
               static_cast<uint64_t>(y_elem) * fm.pitch_or_tiles_x +
               (static_cast<uint64_t>(x_elem) << f.elem_bytes_shift);
    }
    const uint32_t tx = x_elem >> f.tile_w_shift;
    const uint32_t ty = y_elem >> f.tile_h_shift;
    const uint32_t z_grp = z_or_slice >> f.tile_d_shift;
    const uint32_t xx = x_elem & f.tile_w_mask;
    const uint32_t yy = y_elem & f.tile_h_mask;
    const uint32_t zz = z_or_slice & f.tile_d_mask;
    const uint64_t tile_idx = static_cast<uint64_t>(ty) * fm.pitch_or_tiles_x + tx;
    const uint32_t in_tile = static_cast<uint32_t>(fm.lut_x[xx]) + fm.lut_y[yy] + f.lut_z_mip[mip][zz];
    return static_cast<uint64_t>(z_grp) * f.slice_stride + fm.base_offset + (tile_idx << f.tile_bytes_shift) + in_tile;
}

// ---------------------------------------------------------------- Fast tile-by-tile LUT copy kernels
struct alignas(16) Block16 {
    uint64_t lo;
    uint64_t hi;
};

struct ContiguousWriter {
    uint8_t* buf = nullptr;

    bool try_tile_ptr(uint64_t tile_off, uint32_t /*tile_bytes*/, uint8_t*& out_ptr,
                      bool& out_all_zero) const noexcept {
        out_ptr = buf + tile_off;
        out_all_zero = false;
        return true;
    }
    void write_bytes(uint64_t off, const uint8_t* src, size_t n) const noexcept { std::memcpy(buf + off, src, n); }
};

struct ContiguousReader {
    const uint8_t* buf = nullptr;
    uint64_t limit_bytes = UINT64_MAX;

    bool try_tile_ptr(uint64_t tile_off, uint32_t tile_bytes, const uint8_t*& out_ptr,
                      bool& out_all_zero) const noexcept {
        if (limit_bytes == UINT64_MAX || (tile_off <= limit_bytes && tile_bytes <= limit_bytes - tile_off)) {
            out_ptr = buf + tile_off;
            out_all_zero = false;
            return true;
        }
        if (tile_off >= limit_bytes) {
            out_ptr = nullptr;
            out_all_zero = true;
            return true;
        }
        return false; // tile straddles limit_bytes -> fall back to per-element read_bytes
    }
    void read_bytes(uint64_t off, uint8_t* dst, size_t n) const noexcept {
        if (limit_bytes == UINT64_MAX || (off <= limit_bytes && n <= limit_bytes - off)) {
            std::memcpy(dst, buf + off, n);
        } else if (off >= limit_bytes) {
            std::memset(dst, 0, n);
        } else {
            const size_t avail = static_cast<size_t>(limit_bytes - off);
            std::memcpy(dst, buf + off, avail);
            std::memset(dst + avail, 0, n - avail);
        }
    }
};

struct PagedReader {
    static constexpr uint64_t kPage = 65536ull;
    const uint8_t* const* page_ptrs = nullptr;
    size_t page_count = 0;
    uint64_t layout_va_offset = 0;

    bool try_tile_ptr(uint64_t tile_off, uint32_t tile_bytes, const uint8_t*& out_ptr,
                      bool& out_all_zero) const noexcept {
        const uint64_t tile_abs = layout_va_offset + tile_off;
        const uint64_t tile_in_page = tile_abs & (kPage - 1);
        if (tile_in_page + tile_bytes > kPage)
            return false; // tile straddles a 64 KiB page boundary -> fall back to read_bytes
        const uint64_t p = tile_abs >> 16;
        if (p < page_count && page_ptrs != nullptr && page_ptrs[p] != nullptr) {
            out_ptr = page_ptrs[p] + tile_in_page;
            out_all_zero = false;
        } else {
            out_ptr = nullptr;
            out_all_zero = true;
        }
        return true;
    }
    void read_bytes(uint64_t off, uint8_t* dst, size_t n) const noexcept {
        uint64_t abs_off = layout_va_offset + off;
        size_t done = 0;
        while (done < n) {
            const uint64_t p = abs_off >> 16;
            const uint64_t in_p = abs_off & (kPage - 1);
            const size_t chunk = std::min<size_t>(n - done, static_cast<size_t>(kPage - in_p));
            if (p < page_count && page_ptrs != nullptr && page_ptrs[p] != nullptr)
                std::memcpy(dst + done, page_ptrs[p] + in_p, chunk);
            else
                std::memset(dst + done, 0, chunk);
            abs_off += chunk;
            done += chunk;
        }
    }
};

template <typename Elem, bool IntoTiled, bool Is3D, typename Accessor>
void copy_tiled_typed(const ComputedTexture& ct, uint32_t mip, uint32_t slice, const Accessor& acc, uint8_t* linear_buf,
                      uint32_t linear_row_pitch, uint32_t linear_slice_pitch, uint32_t w_elem,
                      uint32_t h_elem) noexcept {
    const auto& plane = ct.layout.plane[0];
    const auto& ml = plane.mip_layout[mip];
    const auto& orig = ct.tail_origins[mip];

    const uint32_t tw = ct.td.tile_w_elem;
    const uint32_t th = ct.td.tile_h_elem;
    const uint32_t td_z = Is3D ? ct.td.tile_d_elem : 1u;
    const uint32_t tile_bytes = ct.td.tile_bytes;
    const uint32_t tiles_x = ct.fast.mips[mip].pitch_or_tiles_x;
    const uint32_t d_elem = Is3D ? ml.depth_or_slices : 1u;
    const uint64_t base_off =
        Is3D ? ct.mip_macro_off[mip] : (static_cast<uint64_t>(slice) * plane.slice_size_bytes + ct.mip_macro_off[mip]);

    static constexpr uint16_t kZeroZ = 0;
    const uint16_t* x_lut = ct.fast.lut_x + orig.tile_x;
    const uint16_t* y_lut = ct.fast.lut_y + orig.tile_y;
    const uint16_t* z_lut = Is3D ? (ct.fast.lut_z + orig.tile_z) : &kZeroZ;

    using TilePtr = std::conditional_t<IntoTiled, uint8_t*, const uint8_t*>;
    for (uint32_t tz = 0, z0 = 0; z0 < d_elem; ++tz, z0 += td_z) {
        const uint32_t z_count = Is3D ? std::min(td_z, d_elem - z0) : 1u;
        const uint64_t z_grp_base = Is3D ? (static_cast<uint64_t>(tz) * ct.z_group_stride + base_off) : base_off;
        for (uint32_t ty = 0, y0 = 0; y0 < h_elem; ++ty, y0 += th) {
            const uint32_t y_count = std::min(th, h_elem - y0);
            const uint64_t tile_row_off = z_grp_base + static_cast<uint64_t>(ty) * tiles_x * tile_bytes;
            for (uint32_t tx = 0, x0 = 0; x0 < w_elem; ++tx, x0 += tw) {
                const uint32_t x_count = std::min(tw, w_elem - x0);
                const uint64_t tile_off = tile_row_off + static_cast<uint64_t>(tx) * tile_bytes;

                TilePtr tile_ptr = nullptr;
                bool all_zero = false;
                if (acc.try_tile_ptr(tile_off, tile_bytes, tile_ptr, all_zero)) {
                    for (uint32_t lz = 0; lz < z_count; ++lz) {
                        uint8_t* const l_slice =
                            Is3D ? (linear_buf + static_cast<uint64_t>(z0 + lz) * linear_slice_pitch) : linear_buf;
                        if constexpr (!IntoTiled) {
                            if (all_zero) {
                                for (uint32_t ly = 0; ly < y_count; ++ly) {
                                    uint8_t* const l_row = l_slice + static_cast<uint64_t>(y0 + ly) * linear_row_pitch +
                                                           static_cast<uint64_t>(x0) * sizeof(Elem);
                                    std::memset(l_row, 0, static_cast<size_t>(x_count) * sizeof(Elem));
                                }
                                continue;
                            }
                        }
                        TilePtr const t_slice = Is3D ? (tile_ptr + z_lut[lz]) : tile_ptr;
                        for (uint32_t ly = 0; ly < y_count; ++ly) {
                            TilePtr const t_row = t_slice + y_lut[ly];
                            uint8_t* const l_row = l_slice + static_cast<uint64_t>(y0 + ly) * linear_row_pitch +
                                                   static_cast<uint64_t>(x0) * sizeof(Elem);
                            if constexpr (IntoTiled) {
                                for (uint32_t lx = 0; lx < x_count; ++lx) {
                                    Elem v;
                                    std::memcpy(&v, l_row + static_cast<size_t>(lx) * sizeof(Elem), sizeof(Elem));
                                    std::memcpy(t_row + x_lut[lx], &v, sizeof(Elem));
                                }
                            } else {
                                for (uint32_t lx = 0; lx < x_count; ++lx) {
                                    Elem v;
                                    std::memcpy(&v, t_row + x_lut[lx], sizeof(Elem));
                                    std::memcpy(l_row + static_cast<size_t>(lx) * sizeof(Elem), &v, sizeof(Elem));
                                }
                            }
                        }
                    }
                } else {
                    if constexpr (!IntoTiled) {
                        for (uint32_t lz = 0; lz < z_count; ++lz) {
                            const uint64_t t_slice = Is3D ? (tile_off + z_lut[lz]) : tile_off;
                            uint8_t* const l_slice =
                                Is3D ? (linear_buf + static_cast<uint64_t>(z0 + lz) * linear_slice_pitch) : linear_buf;
                            for (uint32_t ly = 0; ly < y_count; ++ly) {
                                const uint64_t t_row = t_slice + y_lut[ly];
                                uint8_t* const l_row = l_slice + static_cast<uint64_t>(y0 + ly) * linear_row_pitch +
                                                       static_cast<uint64_t>(x0) * sizeof(Elem);
                                for (uint32_t lx = 0; lx < x_count; ++lx)
                                    acc.read_bytes(t_row + x_lut[lx], l_row + static_cast<size_t>(lx) * sizeof(Elem),
                                                   sizeof(Elem));
                            }
                        }
                    }
                }
            }
        }
    }
}

template <bool IntoTiled, bool Is3D, typename Accessor>
void dispatch_tiled_bpe(const ComputedTexture& ct, uint32_t mip, uint32_t slice, const Accessor& acc,
                        uint8_t* linear_buf, uint32_t linear_row_pitch, uint32_t linear_slice_pitch, uint32_t w_elem,
                        uint32_t h_elem) noexcept {
    switch (ct.fmt.bytes_per_element) {
    case 1:
        copy_tiled_typed<uint8_t, IntoTiled, Is3D>(ct, mip, slice, acc, linear_buf, linear_row_pitch,
                                                   linear_slice_pitch, w_elem, h_elem);
        return;
    case 2:
        copy_tiled_typed<uint16_t, IntoTiled, Is3D>(ct, mip, slice, acc, linear_buf, linear_row_pitch,
                                                    linear_slice_pitch, w_elem, h_elem);
        return;
    case 4:
        copy_tiled_typed<uint32_t, IntoTiled, Is3D>(ct, mip, slice, acc, linear_buf, linear_row_pitch,
                                                    linear_slice_pitch, w_elem, h_elem);
        return;
    case 8:
        copy_tiled_typed<uint64_t, IntoTiled, Is3D>(ct, mip, slice, acc, linear_buf, linear_row_pitch,
                                                    linear_slice_pitch, w_elem, h_elem);
        return;
    case 16:
        copy_tiled_typed<Block16, IntoTiled, Is3D>(ct, mip, slice, acc, linear_buf, linear_row_pitch,
                                                   linear_slice_pitch, w_elem, h_elem);
        return;
    }
}

template <bool IntoTiled, typename Accessor>
void copy_subresource_impl(const ComputedTexture& ct, uint32_t subresource, const Accessor& acc, uint8_t* linear_buf,
                           uint32_t linear_row_pitch, uint32_t linear_slice_pitch) noexcept {
    const uint32_t slice = ct.is_3d ? 0u : (subresource / ct.mip_levels);
    const uint32_t mip = ct.is_3d ? subresource : (subresource % ct.mip_levels);
    const auto& plane = ct.layout.plane[0];
    const auto& ml = plane.mip_layout[mip];

    // Bound the copied element extent by the linear footprint the caller's pitches describe: the game rounds BC
    // dimensions up to 4-texel multiples for XGCreateTextureComputer (0x144ecca85–0x144eccaa3) while supplying
    // slot 8 pitches computed from the unrounded engine descriptor (0x1416f71a0–0x1416f71fb).
    uint32_t w_elem = ml.width_elements;
    uint32_t h_elem = ml.height_elements;
    if (linear_row_pitch > 0u) {
        w_elem = std::min(w_elem, linear_row_pitch / ct.fmt.bytes_per_element);
        if (linear_slice_pitch > 0u)
            h_elem = std::min(h_elem, linear_slice_pitch / linear_row_pitch);
    }

    if (ct.td.swizzle_mode == kXgLayoutLinear) {
        const size_t row_bytes = static_cast<size_t>(w_elem) * ct.fmt.bytes_per_element;
        const uint32_t z_count = ct.is_3d ? ml.depth_or_slices : 1u;
        for (uint32_t z = 0; z < z_count; ++z) {
            const uint32_t s = ct.is_3d ? z : slice;
            const uint64_t t_slice = static_cast<uint64_t>(s) * plane.array_slice_stride + ml.offset_bytes;
            uint8_t* const l_slice = linear_buf + static_cast<uint64_t>(z) * linear_slice_pitch;
            for (uint32_t y = 0; y < h_elem; ++y) {
                if constexpr (IntoTiled)
                    acc.write_bytes(t_slice + static_cast<uint64_t>(y) * ml.pitch_bytes,
                                    l_slice + static_cast<uint64_t>(y) * linear_row_pitch, row_bytes);
                else
                    acc.read_bytes(t_slice + static_cast<uint64_t>(y) * ml.pitch_bytes,
                                   l_slice + static_cast<uint64_t>(y) * linear_row_pitch, row_bytes);
            }
        }
        return;
    }

    if (ct.td.is_thick_3d)
        dispatch_tiled_bpe<IntoTiled, true>(ct, mip, slice, acc, linear_buf, linear_row_pitch, linear_slice_pitch,
                                            w_elem, h_elem);
    else
        dispatch_tiled_bpe<IntoTiled, false>(ct, mip, slice, acc, linear_buf, linear_row_pitch, linear_slice_pitch,
                                             w_elem, h_elem);
}

// ---------------------------------------------------------------- XGTextureAddressComputer COM object (Q24)
constexpr char kXgComputerName[] = "XGTextureAddressComputer";

struct XgTextureComputer {
    void* const* vtable;
    std::atomic<uint32_t> ref_count{1};
    ComputedTexture ct;
};

GFX_MS_ABI uint32_t xg_add_ref(XgTextureComputer* self) {
    return self->ref_count.fetch_add(1) + 1;
}

GFX_MS_ABI uint32_t xg_release(XgTextureComputer* self) {
    uint32_t r = self->ref_count.fetch_sub(1) - 1;
    if (r == 0)
        delete self;
    return r;
}

// Slot 2 (+0x10): GetResourceLayout(self, &layout)
GFX_MS_ABI int32_t xg_get_resource_layout(XgTextureComputer* self, XgResourceLayout* out_layout) {
    if (!out_layout)
        return kE_POINTER;
    std::memcpy(out_layout, &self->ct.layout, sizeof(XgResourceLayout));
    return kS_OK;
}

// Slot 3 (+0x18): GetResourceSizeBytes(self)
GFX_MS_ABI uint64_t xg_get_resource_size_bytes(XgTextureComputer* self) {
    return self->ct.layout.size_bytes;
}

// Slot 4 (+0x20): GetResourceBaseAlignmentBytes(self)
GFX_MS_ABI uint64_t xg_get_resource_base_alignment_bytes(XgTextureComputer* self) {
    return self->ct.layout.base_alignment_bytes;
}

// Slot 5 (+0x28): GetMipLevelOffsetBytes(self, plane, mip)
GFX_MS_ABI uint64_t xg_get_mip_level_offset_bytes(XgTextureComputer* self, uint32_t plane, uint32_t mip) {
    const auto& ct = self->ct;
    if (__builtin_expect(plane != 0u || mip >= ct.mip_levels, 0))
        stop_xg_unverified_ms("mip_offset_range", "GetMipLevelOffsetBytes out-of-range plane/mip", (plane << 16) | mip,
                              reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    return ct.layout.plane[0].mip_layout[mip].offset_bytes;
}

// Slot 6 (+0x30): GetTexelElementOffsetBytes(self, plane, mip, x, y, zOrSlice, sample, pBitPosition)
GFX_MS_ABI uint64_t xg_get_texel_offset(XgTextureComputer* self, uint32_t plane, uint32_t mip, uint64_t x, uint32_t y,
                                        uint32_t z_or_slice, uint32_t sample, uint32_t* out_bit_position) {
    const FastTexelAddr& f = self->ct.fast;
    if (__builtin_expect((plane | sample) != 0u, 0))
        stop_xg_unverified_ms("texel_offset_plane_sample", "GetTexelElementOffsetBytes nonzero plane/sample",
                              plane | (sample << 16), reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    if (__builtin_expect(mip >= f.mip_levels, 0))
        stop_xg_unverified_ms("texel_offset_range", "GetTexelElementOffsetBytes out-of-range mip/slice",
                              (mip << 16) | z_or_slice, reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    const FastMipAddr& fm = f.mips[mip];
    if (__builtin_expect(z_or_slice >= fm.max_z, 0))
        stop_xg_unverified_ms("texel_offset_range", "GetTexelElementOffsetBytes out-of-range mip/slice",
                              (mip << 16) | z_or_slice, reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    if (out_bit_position)
        *out_bit_position = 0u; // All supported formats are byte-aligned (>= 1 byte/element).
    return texel_offset_bytes_fast(f, fm, mip, static_cast<uint32_t>(x), y, z_or_slice);
}

// Slot 8 (+0x40): CopyIntoSubresource(self, tiledDst, plane, subresource, linearSrc, srcRowPitchBytes, srcSlicePitch)
GFX_MS_ABI int32_t xg_copy_into_subresource(XgTextureComputer* self, void* tiled_dst, uint32_t plane,
                                            uint32_t subresource, const void* linear_src, uint32_t src_row_pitch,
                                            uint32_t src_slice_pitch) {
    if (!tiled_dst || !linear_src)
        return kE_POINTER;
    const auto& ct = self->ct;
    const uint32_t max_sub = ct.is_3d ? ct.mip_levels : (ct.mip_levels * ct.array_slices);
    if (plane != 0 || subresource >= max_sub)
        stop_xg_unverified("copy_into_range", "CopyIntoSubresource out-of-range plane/subresource", subresource,
                           reinterpret_cast<uint64_t>(__builtin_return_address(0)));

    copy_subresource_impl<true>(ct, subresource, ContiguousWriter{static_cast<uint8_t*>(tiled_dst)},
                                const_cast<uint8_t*>(static_cast<const uint8_t*>(linear_src)), src_row_pitch,
                                src_slice_pitch);
    return kS_OK;
}

// Slot 9 (+0x48): CopyFromSubresource(self, linearDst, plane, subresource, sample, tiledSrc, dstRowPitch, dstSlice)
GFX_MS_ABI int32_t xg_copy_from_subresource(XgTextureComputer* self, void* linear_dst, uint32_t plane,
                                            uint32_t subresource, uint32_t sample, const void* tiled_src,
                                            uint32_t dst_row_pitch, uint32_t dst_slice_pitch) {
    if (!linear_dst || !tiled_src)
        return kE_POINTER;
    const auto& ct = self->ct;
    const uint32_t max_sub = ct.is_3d ? ct.mip_levels : (ct.mip_levels * ct.array_slices);
    if (plane != 0 || sample != 0 || subresource >= max_sub)
        stop_xg_unverified("copy_from_range", "CopyFromSubresource out-of-range plane/sample/subresource",
                           subresource | (sample << 16), reinterpret_cast<uint64_t>(__builtin_return_address(0)));

    copy_subresource_impl<false>(ct, subresource, ContiguousReader{static_cast<const uint8_t*>(tiled_src), UINT64_MAX},
                                 static_cast<uint8_t*>(linear_dst), dst_row_pitch, dst_slice_pitch);
    return kS_OK;
}

// Slot 10 (+0x50): GetResourceTiling — guest multiplies returned tile counts and start tiles by 16
// to get 4 KiB streaming pages (0x1451fbbb3–0x1451fbc51), so ONLY 64 KiB tile modes (0x10a/0x109) are verified.
// Matches GDK xg_xs.dll: returns HRESULT and indexes tilings[] by D3D12 subresource (slice * mip_levels + mip),
// leaving packed-mip slots untouched and reporting the count of standard subresources written in *inout_num_tilings.
GFX_MS_ABI int32_t xg_get_resource_tiling(XgTextureComputer* self, uint32_t* total_tiles, XgPackedMipInfo* packed_info,
                                          XgTileShape* standard_tile_shape, uint32_t* inout_num_tilings,
                                          uint32_t first_subresource, XgSubresourceTiling* tilings) {
    const auto& ct = self->ct;
    if (ct.td.swizzle_mode != kXgLayout64kbD && ct.td.swizzle_mode != kXgLayout64kbS) {
        stop_xg_unverified("slot10_non_64kib",
                           "GetResourceTiling (slot 10) called on non-64KiB layout (guest assumes 64KiB tiles)",
                           ct.td.swizzle_mode, reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    }
    if (total_tiles)
        *total_tiles = ct.total_tiles;
    if (packed_info)
        *packed_info = ct.packed_info;
    if (standard_tile_shape)
        *standard_tile_shape = ct.tile_shape;
    if (inout_num_tilings) {
        const uint32_t num_std = ct.packed_info.num_standard_mips;
        const uint32_t total_sub = ct.mip_levels * ct.array_slices;
        const uint32_t cap = *inout_num_tilings;
        const uint32_t avail = (first_subresource < total_sub) ? (total_sub - first_subresource) : 0u;
        const uint32_t span = std::min(cap, avail);
        uint32_t written_std = 0u;
        for (uint32_t i = 0; i < span; ++i) {
            const uint32_t sr = first_subresource + i;
            const uint32_t slice = sr / ct.mip_levels;
            const uint32_t mip = sr % ct.mip_levels;
            if (mip >= num_std)
                continue;
            if (tilings) {
                XgSubresourceTiling st = ct.slice0_tilings[mip];
                st.start_tile_index_in_overall_res += slice * ct.tiles_per_slice;
                tilings[i] = st;
            }
            ++written_std;
        }
        *inout_num_tilings = written_std;
    }
    return kS_OK;
}

// Slot 12 (+0x60): IsTiledResource(self)
GFX_MS_ABI bool xg_is_tiled_resource(const XgTextureComputer* self) {
    return self->ct.is_tiled_resource;
}

const std::array<void*, 16>& xg_computer_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kXgComputerName, 16>();
        t[0] = reinterpret_cast<void*>(&xg_add_ref);
        t[1] = reinterpret_cast<void*>(&xg_release);
        t[2] = reinterpret_cast<void*>(&xg_get_resource_layout);
        t[3] = reinterpret_cast<void*>(&xg_get_resource_size_bytes);
        t[4] = reinterpret_cast<void*>(&xg_get_resource_base_alignment_bytes);
        t[5] = reinterpret_cast<void*>(&xg_get_mip_level_offset_bytes);
        t[6] = reinterpret_cast<void*>(&xg_get_texel_offset);
        t[8] = reinterpret_cast<void*>(&xg_copy_into_subresource);
        t[9] = reinterpret_cast<void*>(&xg_copy_from_subresource);
        t[10] = reinterpret_cast<void*>(&xg_get_resource_tiling);
        t[12] = reinterpret_cast<void*>(&xg_is_tiled_resource);
        return t;
    }();
    return vt;
}

} // namespace

FormatMetrics format_metrics(uint32_t dxgi_format) noexcept {
    switch (dxgi_format) {
    // 8-byte BC blocks (4x4)
    case 70:
    case 71:
    case 72: // BC1
    case 79:
    case 80:
    case 81: // BC4
        return {8, 4, 4, true};
    // 16-byte BC blocks (4x4)
    case 73:
    case 74:
    case 75: // BC2
    case 76:
    case 77:
    case 78: // BC3
    case 82:
    case 83:
    case 84: // BC5
    case 94:
    case 95:
    case 96: // BC6H
    case 97:
    case 98:
    case 99: // BC7
        return {16, 4, 4, true};
    // 16-byte uncompressed
    case 1:
    case 2:
    case 3:
    case 4: // R32G32B32A32
        return {16, 1, 1, false};
    // 8-byte uncompressed
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14: // R16G16B16A16
    case 15:
    case 16:
    case 17:
    case 18: // R32G32
    case 19:
    case 20: // R32G8X24 / D32_FLOAT_S8X24
        return {8, 1, 1, false};
    // 4-byte uncompressed
    case 23:
    case 24:
    case 25: // R10G10B10A2
    case 26: // R11G11B10_FLOAT
    case 27:
    case 28:
    case 29:
    case 30:
    case 31:
    case 32: // R8G8B8A8
    case 33:
    case 34:
    case 35:
    case 36:
    case 37:
    case 38: // R16G16
    case 39:
    case 40:
    case 41:
    case 42:
    case 43: // R32 / D32
    case 44:
    case 45: // R24G8 / D24S8
    case 67: // R9G9B9E5
    case 87:
    case 90:
    case 91: // B8G8R8A8
        return {4, 1, 1, false};
    // 2-byte uncompressed
    case 48:
    case 49:
    case 50:
    case 51:
    case 52: // R8G8
    case 53:
    case 54:
    case 55:
    case 56:
    case 57:
    case 58:
    case 59: // R16 / D16
    case 85:
    case 86:  // B5G6R5 / B5G5R5A1
    case 115: // B4G4R4A4
        return {2, 1, 1, false};
    // 1-byte uncompressed
    case 60:
    case 61:
    case 62:
    case 63:
    case 64:
    case 65: // R8 / A8
        return {1, 1, 1, false};
    default:
        return {0, 0, 0, false}; // Unverified / unknown format -> callers stop loudly!
    }
}

bool xg_get_mip_tail_origin(void* com_computer, uint32_t mip, XgMipTailOrigin& out) noexcept {
    if (!com_computer)
        return false;
    const auto* comp = static_cast<const XgTextureComputer*>(com_computer);
    if (mip >= comp->ct.mip_levels)
        return false;
    out = comp->ct.tail_origins[mip];
    return true;
}

namespace {
// xg_swizzle_luts(): entry 0 is 0; then each 2D mode's tables (256B_D, 4KB_S, 64KB_D, 64KB_S; by log2 bpe) as x[256],
// y[256];
// then thick 3D 4KB_S's by log2 bpe as x[16], y[16], z[16].
constexpr uint32_t kLut2dAt = 1, kLut3dAt = kLut2dAt + 4 * 5 * 512;
uint32_t lut_2d_at(uint32_t mode, uint32_t log_bpe) noexcept {
    const uint32_t m = mode == kXgLayout256bD ? 0 : mode == kXgLayout4kbS ? 1 : mode == kXgLayout64kbS ? 3 : 2;
    return kLut2dAt + (m * 5 + log_bpe) * 512;
}
uint32_t log2_of(uint32_t v) noexcept {
    return static_cast<uint32_t>(__builtin_ctz(v));
}
} // namespace

const std::vector<uint32_t>& xg_swizzle_luts() {
    static const std::vector<uint32_t> luts = [] {
        std::vector<uint32_t> t(kLut3dAt + 5 * 48, 0u);
        const std::array<SwizzleLut2D, 5>* sets[4] = {&kLut256b, &kLut4k, &kLut64k, &kLut64kS};
        for (uint32_t m = 0; m < 4; ++m)
            for (uint32_t l = 0; l < 5; ++l)
                for (uint32_t i = 0; i < 256; ++i) {
                    t[kLut2dAt + (m * 5 + l) * 512 + i] = (*sets[m])[l].x[i];
                    t[kLut2dAt + (m * 5 + l) * 512 + 256 + i] = (*sets[m])[l].y[i];
                }
        for (uint32_t l = 0; l < 5; ++l)
            for (uint32_t i = 0; i < 16; ++i) {
                t[kLut3dAt + l * 48 + i] = kLut4k3d[l].x[i];
                t[kLut3dAt + l * 48 + 16 + i] = kLut4k3d[l].y[i];
                t[kLut3dAt + l * 48 + 32 + i] = kLut4k3d[l].z[i];
            }
        return t;
    }();
    return luts;
}

namespace {

bool is_cpu_detile_desc_supported(const D3D12ResourceDesc& desc) noexcept {
    if (desc.dimension != 2u && desc.dimension != 3u && desc.dimension != 4u)
        return false;
    if (desc.sample_desc.count > 1u || is_two_plane_depth_stencil(desc.format))
        return false;
    if (desc.dimension == 2u && desc.height != 1u)
        return false;
    if (desc.width == 0u || desc.height == 0u || desc.width > 65536u || desc.height > 65536u)
        return false;
    const uint32_t raw_d = desc.depth_or_array_size ? desc.depth_or_array_size : 1u;
    if (raw_d > 2048u)
        return false;
    const FormatMetrics fm = format_metrics(desc.format);
    if (fm.bytes_per_element == 0u || log2_bpe(fm.bytes_per_element) > 4u)
        return false;
    if (desc.dimension == 2u) {
        if (desc.layout != kXgLayoutLinear && desc.layout != kXgLayoutRowMajor && desc.layout != kXgLayoutDefault)
            return false;
    } else if (desc.dimension == 4u) {
        if (desc.layout != kXgLayoutLinear && desc.layout != kXgLayoutRowMajor && desc.layout != kXgLayout4kbS &&
            desc.layout != kXgLayoutDefault)
            return false;
    } else {
        switch (desc.layout) {
        case kXgLayoutLinear:
        case kXgLayoutRowMajor:
        case kXgLayout256bD:
        case kXgLayout4kbS:
        case kXgLayout64kbS:
        case kXgLayout64kbD:
        case kXgLayout64kbUndefined:
        case kXgLayoutDefault:
            break;
        default:
            return false;
        }
    }
    uint32_t max_dim = std::max(static_cast<uint32_t>(desc.width), desc.height);
    if (desc.dimension == 4u)
        max_dim = std::max(max_dim, raw_d);
    uint32_t max_mips = 1u;
    for (uint32_t m = max_dim; m > 1u; m >>= 1)
        ++max_mips;
    const uint32_t mips = desc.mip_levels ? desc.mip_levels : max_mips;
    return mips <= max_mips && mips <= 15u;
}

template <typename Reader>
bool xg_cpu_detile_subresource_with_reader(const D3D12ResourceDesc& desc, uint32_t subresource, const Reader& reader,
                                           std::vector<uint8_t>& out_linear, uint32_t* out_row_pitch,
                                           uint32_t* out_slice_pitch) {
    if (!is_cpu_detile_desc_supported(desc))
        return false;
    const ComputedTexture ct = build_texture_layout(desc, reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    const uint32_t max_sub = ct.is_3d ? ct.mip_levels : (ct.mip_levels * ct.array_slices);
    if (subresource >= max_sub)
        return false;
    const uint32_t mip = ct.is_3d ? subresource : (subresource % ct.mip_levels);
    const auto& ml = ct.layout.plane[0].mip_layout[mip];
    const uint32_t row_pitch = ml.width_elements * ct.fmt.bytes_per_element;
    const uint32_t slice_pitch = row_pitch * ml.height_elements;
    const uint32_t depth = ct.is_3d ? ml.depth_or_slices : 1u;
    const uint64_t total_bytes = static_cast<uint64_t>(slice_pitch) * depth;
    out_linear.resize(static_cast<size_t>(total_bytes));
    if (out_row_pitch)
        *out_row_pitch = row_pitch;
    if (out_slice_pitch)
        *out_slice_pitch = slice_pitch;
    if (total_bytes == 0)
        return true;

    copy_subresource_impl<false>(ct, subresource, reader, out_linear.data(), row_pitch, slice_pitch);
    return true;
}

} // namespace

bool xg_cpu_detile_subresource(const D3D12ResourceDesc& desc, uint32_t subresource, const uint8_t* tiled_src,
                               uint64_t tiled_bytes, std::vector<uint8_t>& out_linear, uint32_t* out_row_pitch,
                               uint32_t* out_slice_pitch) {
    if (!tiled_src)
        return false;
    return xg_cpu_detile_subresource_with_reader(desc, subresource, ContiguousReader{tiled_src, tiled_bytes},
                                                 out_linear, out_row_pitch, out_slice_pitch);
}

bool xg_cpu_detile_subresource_paged(const D3D12ResourceDesc& desc, uint32_t subresource,
                                     const uint8_t* const* page_ptrs, size_t page_count, uint64_t layout_va_offset,
                                     std::vector<uint8_t>& out_linear, uint32_t* out_row_pitch,
                                     uint32_t* out_slice_pitch) {
    return xg_cpu_detile_subresource_with_reader(desc, subresource,
                                                 PagedReader{page_ptrs, page_count, layout_va_offset}, out_linear,
                                                 out_row_pitch, out_slice_pitch);
}

std::pair<uint64_t, uint64_t> xg_subresource_read_bounds(const XgSubresourceAddressing& a,
                                                         const std::vector<uint32_t>& luts) noexcept {
    if (!a.width_elements || !a.height_elements || !a.depth || !a.bytes_per_element)
        return {0, 0};
    const uint64_t bpe = a.bytes_per_element;
    uint64_t first = 0, last = 0;
    if (a.linear) {
        first = 0;
        last = static_cast<uint64_t>(a.depth - 1) * a.z_stride +
               static_cast<uint64_t>(a.height_elements - 1) * a.row_pitch +
               static_cast<uint64_t>(a.width_elements - 1) * bpe;
    } else {
        auto axis_min = [&](uint32_t n, uint32_t log2_tile, uint32_t lut, uint32_t origin) {
            const uint32_t count = std::min(n, 1u << log2_tile);
            uint64_t m = UINT64_MAX;
            for (uint32_t i = 0; i < count; ++i)
                m = std::min<uint64_t>(m, luts[lut + i + origin]);
            return m;
        };
        auto axis_max = [&](uint32_t n, uint32_t log2_tile, uint64_t tile_stride, uint32_t lut, uint32_t origin) {
            uint64_t m = 0;
            for (uint32_t i = 0; i < n; ++i)
                m = std::max(m, (i >> log2_tile) * tile_stride + luts[lut + (i & ((1u << log2_tile) - 1u)) + origin]);
            return m;
        };
        first = axis_min(a.width_elements, a.log2_tile_w, a.lut_x, a.origin_x) +
                axis_min(a.height_elements, a.log2_tile_h, a.lut_y, a.origin_y) +
                axis_min(a.depth, a.log2_tile_d, a.lut_z, a.origin_z);
        last = axis_max(a.width_elements, a.log2_tile_w, a.tile_bytes, a.lut_x, a.origin_x) +
               axis_max(a.height_elements, a.log2_tile_h, uint64_t(a.tiles_x) * a.tile_bytes, a.lut_y, a.origin_y) +
               axis_max(a.depth, a.log2_tile_d, a.z_stride, a.lut_z, a.origin_z);
    }
    const uint64_t lo = bpe >= 4 ? first : (first & ~3ull);
    const uint64_t hi = bpe >= 4 ? last + bpe : (last & ~3ull) + 4;
    return {lo, hi};
}

bool xg_subresource_page_range(const D3D12ResourceDesc& desc, uint32_t subresource, uint64_t layout_va_offset,
                               uint32_t& out_p0, uint32_t& out_p1) {
    out_p0 = 0;
    out_p1 = 0;
    if (!is_cpu_detile_desc_supported(desc))
        return false;
    std::vector<XgSubresourceAddressing> subs;
    xg_subresource_addressing(desc, subs);
    if (subresource >= subs.size())
        return false;
    const XgSubresourceAddressing& a = subs[subresource];
    const auto [rel_lo, rel_hi] = xg_subresource_read_bounds(a, xg_swizzle_luts());
    if (rel_lo >= rel_hi)
        return false;
    const uint64_t lo = a.base + rel_lo;
    const uint64_t hi = a.base + rel_hi;
    const uint64_t p0 = (layout_va_offset + lo) >> 16;
    const uint64_t p1 = (layout_va_offset + hi + 0xffffull) >> 16;
    if (p0 >= p1 || p1 > UINT32_MAX)
        return false;
    out_p0 = static_cast<uint32_t>(p0);
    out_p1 = static_cast<uint32_t>(p1);
    return true;
}

static uint64_t subresource_base(const ComputedTexture& ct, uint32_t s) noexcept {
    const uint32_t slice = ct.is_3d ? 0u : s / ct.mip_levels;
    const uint32_t mip = ct.is_3d ? s : s % ct.mip_levels;
    if (ct.td.swizzle_mode != kXgLayoutLinear && ct.td.is_thick_3d)
        return ct.mip_macro_off[mip];
    const auto& plane = ct.layout.plane[0];
    return static_cast<uint64_t>(slice) * plane.slice_size_bytes + ct.mip_macro_off[mip];
}

void xg_subresource_addressing(const D3D12ResourceDesc& desc, std::vector<XgSubresourceAddressing>& out) {
    const uint64_t rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if (is_two_plane_depth_stencil(desc.format))
        stop_xg_unverified("two_plane_ds", "two-plane depth-stencil format (stencil plane layout unverified)",
                           desc.format, rip);
    const ComputedTexture ct = build_texture_layout(desc, rip);
    const auto& plane = ct.layout.plane[0];
    const uint32_t subs = ct.is_3d ? ct.mip_levels : ct.mip_levels * ct.array_slices;
    out.clear();
    for (uint32_t s = 0; s < subs; ++s) {
        const uint32_t mip = ct.is_3d ? s : s % ct.mip_levels;
        const auto& ml = plane.mip_layout[mip];
        const auto& orig = ct.tail_origins[mip];
        XgSubresourceAddressing a;
        a.base = subresource_base(ct, s);
        a.width_elements = ml.width_elements;
        a.height_elements = ml.height_elements;
        a.depth = ct.is_3d ? ml.depth_or_slices : 1u;
        a.bytes_per_element = ct.fmt.bytes_per_element;
        if (ct.td.swizzle_mode == kXgLayoutLinear) {
            a.linear = true;
            a.z_stride = ct.is_3d ? plane.array_slice_stride : 0u;
            a.row_pitch = ml.pitch_bytes;
        } else {
            a.tiles_x = std::max(1u, ml.padded_width / ct.td.tile_w_elem);
            a.tile_bytes = ct.td.tile_bytes;
            a.log2_tile_w = log2_of(ct.td.tile_w_elem);
            a.log2_tile_h = log2_of(ct.td.tile_h_elem);
            a.origin_x = orig.tile_x;
            a.origin_y = orig.tile_y;
            if (ct.td.is_thick_3d) {
                a.z_stride = ct.z_group_stride;
                a.log2_tile_d = log2_of(ct.td.tile_d_elem);
                a.origin_z = orig.tile_z;
                a.lut_x = kLut3dAt + ct.log_bpe * 48;
                a.lut_y = a.lut_x + 16;
                a.lut_z = a.lut_x + 32;
            } else {
                a.lut_x = lut_2d_at(ct.td.swizzle_mode, ct.log_bpe);
                a.lut_y = a.lut_x + 256;
            }
        }
        out.push_back(a);
    }
}

uint64_t XgLayoutSpans::bytes_from_mip(uint32_t first_mip) const noexcept {
    if (first_mip == 0)
        return layout_bytes;
    if (first_mip >= layout_mips || spans.empty())
        return 0;
    uint64_t need = 0;
    for (const XgMipSpan& sp : spans)
        if (sp.mip >= first_mip)
            need = std::max(need, sp.end);
    return need;
}

XgLayoutSpans xg_compute_layout_spans(const D3D12ResourceDesc& desc) {
    XgLayoutSpans out{};
    if (desc.dimension <= 1u || desc.sample_desc.count > 1u || is_two_plane_depth_stencil(desc.format))
        return out;
    const uint64_t rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const ComputedTexture ct = build_texture_layout(desc, rip);
    const uint32_t subs = ct.is_3d ? ct.mip_levels : ct.mip_levels * ct.array_slices;
    out.layout_bytes = ct.layout.size_bytes;
    out.layout_mips = ct.mip_levels;
    if (!subs)
        return out;
    if (ct.is_3d) {
        // 3D textures interleave mips per Z slice (linear) or per tile_d Z group (thick 3D):
        // emit one span per occupied Z group of every mip, matching texel_offset_bytes() and GpuDetiler.
        const auto& plane = ct.layout.plane[0];
        if (ct.td.is_thick_3d) {
            const uint32_t td_z = ct.td.tile_d_elem;
            for (uint32_t mip = 0; mip < ct.mip_levels; ++mip) {
                const auto& ml = plane.mip_layout[mip];
                const uint32_t d_elem = std::max(1u, ml.depth_or_slices);
                const uint32_t num_groups = (d_elem + td_z - 1u) / td_z;
                const uint64_t group_bytes =
                    ml.is_mip_tail ? static_cast<uint64_t>(ct.td.tile_bytes) : ml.slice_2d_size_bytes * td_z;
                for (uint32_t z_grp = 0; z_grp < num_groups; ++z_grp) {
                    const uint64_t begin = static_cast<uint64_t>(z_grp) * ct.z_group_stride + ct.mip_macro_off[mip];
                    const uint64_t end = std::min(begin + group_bytes, out.layout_bytes);
                    out.spans.push_back({begin, end, mip});
                }
            }
        } else if (ct.mip_levels == 1u) {
            out.spans.push_back({0u, out.layout_bytes, 0u});
        } else {
            for (uint32_t mip = 0; mip < ct.mip_levels; ++mip) {
                const auto& ml = plane.mip_layout[mip];
                const uint32_t d_elem = std::max(1u, ml.depth_or_slices);
                const uint64_t slice_bytes = ml.slice_2d_size_bytes;
                for (uint32_t z = 0; z < d_elem; ++z) {
                    const uint64_t begin = static_cast<uint64_t>(z) * ct.z_group_stride + ct.mip_macro_off[mip];
                    const uint64_t end = std::min(begin + slice_bytes, out.layout_bytes);
                    out.spans.push_back({begin, end, mip});
                }
            }
        }
        return out;
    }
    std::vector<uint64_t> bases;
    bases.reserve(subs);
    out.spans.reserve(subs);
    for (uint32_t s = 0; s < subs; ++s) {
        const uint32_t mip = ct.is_3d ? s : s % ct.mip_levels;
        const uint64_t base = subresource_base(ct, s);
        bases.push_back(base);
        out.spans.push_back({base, out.layout_bytes, mip});
    }
    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
    for (XgMipSpan& sp : out.spans) {
        const auto it = std::upper_bound(bases.begin(), bases.end(), sp.begin);
        sp.end = it != bases.end() ? *it : out.layout_bytes;
    }
    return out;
}

// A multisampled 2D texture's size and alignment, sufficient whatever swizzle mode the console chose (q24: its
// layout library is not in the package). On GFX10.3 a multisampled 2D surface takes a Z or R mode with an XOR
// (addrlib Gfx10Lib::ValidateSwModeParams, Gfx10MsaaSwModeMask): 64KB_Z_X, 64KB_R_X, VAR_Z_X, VAR_R_X. The 64 KiB
// modes' size does not depend on the chip's pipes; a VAR block is 16 KiB times the pipe count (log2 14 to 20 over
// addrlib's 1 to 64 pipes), which is not known for the console, so every block size is taken and the largest
// answer kept. A thin block of 2^b bytes holds 2^(b - log2 bytes - log2 samples) pixels, width first when log2
// samples is even or b odd (Lib::ComputeThinBlockDimension). Added: an FMASK (colour; at most 32 bits a pixel) and
// a stencil plane (two-plane depth), each the same bound, and the metadata (CMASK, HTILE, DCC: under a 16th of the
// data) with one more largest block. Checked against addrlib's own answer for every mode and pipe count and against
// RADV's vkGetImageMemoryRequirements (data, FMASK and CMASK) on this machine's GFX10.3 Radeon (test_xg_layout).
// The texture's bytes are never read or written raw (vk_init.cpp on_memory_changed, refresh_guest_image_locked), so
// nothing depends on which mode it was.
D3D12ResourceAllocationInfo msaa_allocation_bound(const D3D12ResourceDesc& desc) noexcept {
    const uint64_t rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const uint32_t samples = desc.sample_desc.count;
    const FormatMetrics fm = format_metrics(desc.format);
    const uint32_t lb = log2_bpe(fm.bytes_per_element), ls = log2_bpe(samples);
    if (desc.dimension != 3u || desc.mip_levels > 1u || ls == UINT32_MAX || samples > 8u || !fm.bytes_per_element ||
        fm.is_bc || lb == UINT32_MAX) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "xg_layout: a multisampled texture outside the bounded case (2D, one mip, 2/4/8 samples, an "
                      "uncompressed format): dimension %u, format %u, %u mips, %u samples",
                      desc.dimension, desc.format, desc.mip_levels, samples);
        stop_loudly_reason("xg_layout", "msaa_unbounded", buf, rip);
    }
    const uint64_t w = std::max<uint64_t>(1, desc.width), h = std::max<uint32_t>(1, desc.height);
    const uint64_t slices = std::max<uint32_t>(1, desc.depth_or_array_size);
    constexpr uint32_t kLargestBlockLog2 = 20; // VAR at 64 pipes
    auto plane = [&](uint32_t log2_bytes, uint32_t log2_samples) {
        uint64_t most = 0;
        for (uint32_t b = 14; b <= kLargestBlockLog2; ++b) { // VAR 1..64 pipes; 64 KiB is b = 16
            const uint32_t pixels = b - log2_bytes - log2_samples;
            const bool width_first = (log2_samples & 1) == 0 || (b & 1) != 0;
            const uint32_t lw = (pixels + (width_first ? 1 : 0)) / 2, lh = pixels - lw;
            most = std::max(most,
                            align_up(w, 1ull << lw) * align_up(h, 1ull << lh) * slices << (log2_bytes + log2_samples));
        }
        return most;
    };
    const bool depth = fm.bytes_per_element && is_two_plane_depth_stencil(desc.format);
    const uint64_t data = plane(lb, ls);
    uint64_t size = data + data / 16 + (1ull << kLargestBlockLog2); // the data, its metadata
    if (depth)
        size += plane(0, ls); // the stencil plane: one byte a sample
    else
        size += plane(2, 0); // FMASK
    return {align_up(size, 1ull << kLargestBlockLog2), 1ull << kLargestBlockLog2};
}

// The console's D16_UNORM_S8_UINT (DXGI 118). Its layout is not in the package (q24); on AMD a depth-stencil surface
// is two surfaces, the depth and the stencil, each tiled on its own, and HTILE beside them (Mesa's ac_surface; RADV's
// answer for the same image, test_xg_layout). So: the depth plane laid out as a 16-bit surface and the stencil as an
// 8-bit one, in the same mode through the verified 2D layouts, each aligned to the larger alignment, plus HTILE with
// its padding (an eighth of the depth plane and one 64 KiB block: RADV pads it to more than its four bytes per 8x8).
// Its bytes are never read raw (XGCreateTextureComputer stops on a two-plane depth format), so only the size has to be
// sufficient.
D3D12ResourceAllocationInfo d16s8_allocation_bound(const D3D12ResourceDesc& desc) noexcept {
    const uint64_t rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    D3D12ResourceDesc plane = desc;
    plane.format = 56u; // R16_UNORM
    const ComputedTexture d = build_texture_layout(plane, rip);
    plane.format = 61u; // R8_UNORM
    const ComputedTexture st = build_texture_layout(plane, rip);
    const uint64_t align = std::max<uint64_t>({d.layout.base_alignment_bytes, st.layout.base_alignment_bytes, 0x10000});
    const uint64_t depth = align_up(d.layout.size_bytes, align);
    const uint64_t size = depth + align_up(st.layout.size_bytes, align) + align_up(depth / 8 + 0x10000, align);
    return {size, align};
}

D3D12ResourceAllocationInfo compute_resource_allocation_info(const D3D12ResourceDesc& desc) noexcept {
    if (desc.dimension == 1u) { // BUFFER
        uint64_t align = desc.alignment ? desc.alignment : 0x10000ull;
        uint64_t sz = align_up(desc.width, 256u);
        return {sz, align};
    }
    if (desc.sample_desc.count > 1u)
        return msaa_allocation_bound(desc);
    if (desc.format == 118u)
        return d16s8_allocation_bound(desc);
    ComputedTexture ct = build_texture_layout(desc, reinterpret_cast<uint64_t>(__builtin_return_address(0)));
    uint64_t align = ct.layout.base_alignment_bytes;
    if (desc.alignment == 0x1000u && align <= 0x1000u)
        align = 0x1000u;
    uint64_t size = align_up(ct.layout.size_bytes, align);
    return {size, align};
}

extern "C" {

GFX_MS_ABI int32_t host_XGCreateTextureComputer(const D3D12ResourceDesc* desc, void** out_computer) {
    if (!desc || !out_computer)
        return kE_POINTER;
    const uint64_t caller_rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if (is_two_plane_depth_stencil(desc->format))
        stop_xg_unverified("two_plane_ds", "two-plane depth-stencil format (stencil plane layout unverified)",
                           desc->format, caller_rip);
    ComputedTexture ct = build_texture_layout(*desc, caller_rip);
    auto* comp = new (std::nothrow) XgTextureComputer();
    if (!comp)
        return kE_OUTOFMEMORY;
    comp->vtable = xg_computer_vtable().data();
    comp->ct = ct;
    *out_computer = comp;
    return kS_OK;
}

GFX_MS_ABI int32_t host_XGSuggestSwizzleMode(const D3D12ResourceDesc* desc, uint32_t flags, uint32_t* out_layout) {
    if (!desc || !out_layout)
        return kE_POINTER;
    if (flags > kXgSuggestSwizzleFlagOptimizeForMemoryFootprint)
        return kE_INVALIDARG;
    *out_layout = suggest_swizzle_mode(*desc, flags);
    return kS_OK;
}

} // extern "C"

void register_xg_imports(ImportRegistry& registry) {
    registry.bind("xg_xs.dll", "XGCreateTextureComputer", reinterpret_cast<void*>(&host_XGCreateTextureComputer));
    registry.bind("xg_xs.dll", "XGSuggestSwizzleMode", reinterpret_cast<void*>(&host_XGSuggestSwizzleMode));
}

} // namespace host::gfx
