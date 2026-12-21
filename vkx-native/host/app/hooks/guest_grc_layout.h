#pragma once
// Single owner of stock RAGE grcTexture / grcBuffer / grcTextureView / gfxContext field offsets and safe guest-memory
// readers (backed by guest_read.h / host::os::read_memory), shared by host/app observation hooks
// (rt_pool_hooks.cpp, streamed_texture_hooks.cpp).
//
// All offsets verified by disassembly against title.exe (native/names/structs.toml, read).

#include "guest_read.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace host::app::guest_grc {

// Shared 0x18-byte grcResource header (grcResource_InitHeader 0x140320090, read) + grcTexture / grcBuffer tail.
inline constexpr size_t kElementCountOff = 0x08;  // u32 element_count (textures: total elements)
inline constexpr size_t kElementStrideOff = 0x0c; // u16 low 12 bits = element_stride (0xfff mask)
inline constexpr uint16_t kElementStrideMask = 0x0fffu;
inline constexpr size_t kBindFlagsOff = 0x0e;     // u16 bind_flags
inline constexpr size_t kResourceFlagsOff = 0x10; // u16 (kind in bits 7..12, non-pooled bit 2)
inline constexpr uint16_t kResourceKindMask = 0x1f80u;
inline constexpr uint16_t kResourceKindTexture = 0x0980u; // kind 0x13 << 7
inline constexpr size_t kMemoryOff = 0x18;                // u64 backing memory pointer / VA
inline constexpr size_t kD3dResourceOff = 0x20;           // u64 ID3D12Resource*
inline constexpr size_t kViewPtrOff = 0x28;               // u64 grcTextureView* (persistent SRV view)
inline constexpr size_t kExtraDataOff = 0x30;             // u64 tagged extra_data chain head (low 3 bits = tag)
inline constexpr size_t kTexDescOff = 0x38;               // 14-byte gfxTextureDesc embedded in grcTexture
inline constexpr size_t kTexUsageFlagsOff = 0x4c;         // u16 usage_flags (grcTexture)

inline constexpr size_t kBufferHeaderSize = 0x40;
inline constexpr size_t kTextureHeaderSize = 0x50;

// grcTextureView offsets (read: sub_144ecc510, grcTextureView_CreateSrv 0x14501f530).
inline constexpr size_t kViewTextureOff = 0x08;    // u64 owning grcTexture*
inline constexpr size_t kViewDescHandleOff = 0x18; // u64 persistent descriptor handle

// gfxContext / gfxComputeContext offsets (native/names/structs.toml, read: 0x140369a50, 0x144e8a640, 0x1456a4960).
inline constexpr size_t kGfxCtxRenderPassIdOff = 0x08;        // u32 gfxRenderPassId (0xffffffff when unset)
inline constexpr size_t kGfxCtxPairedComputeOff = 0x12188;    // gfxContext -> gfxComputeContext*
inline constexpr size_t kGfxComputeCtxPairedGfxOff = 0x12188; // gfxComputeContext -> paired gfxContext*
inline constexpr size_t kGfxCtxCmdListOff = 0x127c8;
inline constexpr size_t kGfxComputeCtxCmdListOff = 0x12348;

template <typename T> inline T read_unaligned(const uint8_t* p, size_t off) noexcept {
    T v{};
    std::memcpy(&v, p + off, sizeof(T));
    return v;
}

template <typename T> inline bool safe_read_field(uint64_t addr, T& out) noexcept {
    return addr != 0 && safe_read_bytes(addr, &out, sizeof(T));
}

inline uint64_t safe_read_backing_va(uint64_t grc_obj) noexcept {
    uint64_t raw = 0;
    return (grc_obj && safe_read_field(grc_obj + kMemoryOff, raw)) ? raw : 0;
}

inline uint64_t safe_read_backing_bytes(uint64_t grc_obj) noexcept {
    if (!grc_obj)
        return 0;
    uint8_t buf[6]{};
    if (!safe_read_bytes(grc_obj + kElementCountOff, buf, sizeof(buf)))
        return 0;
    const uint32_t count = read_unaligned<uint32_t>(buf, 0);
    const uint16_t stride_word = read_unaligned<uint16_t>(buf, 4);
    return uint64_t(count) * uint64_t(stride_word & kElementStrideMask);
}

inline uint64_t safe_read_view_desc_handle(uint64_t grc_tex) noexcept {
    uint64_t view_ptr = 0;
    if (!grc_tex || !safe_read_field(grc_tex + kViewPtrOff, view_ptr) || !view_ptr)
        return 0;
    uint64_t handle = 0;
    return safe_read_field(view_ptr + kViewDescHandleOff, handle) ? handle : 0;
}

} // namespace host::app::guest_grc
