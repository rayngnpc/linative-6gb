#pragma once

// Direct command-list operation enums, plain POD call-parameter structs, and per-list no-access guard pages (q17).
//
// Commands are recorded directly into Vulkan command buffers at each ID3D12GraphicsCommandList vtable call on the
// calling game thread (no capture-and-replay bytecode stream).
//
// The game's cursor: with no room the list's +0x18 (cursor), +0x28 (draw limit) and +0x30 (state limit) all point at
// a per-list PROT_NONE guard page (GuardPages), so every inline write site (29 room tests, q17) falls back to its
// vtable call and any unchecked inline write faults naming the writing instruction.

#include <cstddef>
#include <cstdint>

#include "gfx/gfx_abi.h"

namespace host::gfx {

class Image;
class QueryPool;

// Operation identifiers for GPU breadcrumbs (Recording::OpTrace), NV checkpoints, twin-flush attribution, and
// per-segment content classification.
enum class CmdOp : uint8_t {
    Nop = 0,
    // render targets, clears
    ClearRenderTargetView = 1,
    ClearDepthStencilView = 2,
    OMSetRenderTargets = 3,
    // synchronisation
    Barrier = 4,
    ImageBarrier = 5,
    // queries
    BeginQuery = 8,
    EndQuery = 9,
    ResolveQueryData = 10,
    // console writes and waits (q23)
    WriteDword = 11,     // slot 71: 32-bit write after preceding work
    WriteTimestamp = 12, // slot 72 flag 1: 64-bit GPU timestamp after preceding work
    WaitMemory = 13,     // slot 74
    // console state
    SetDepthBounds = 14,
    SetPipelineBool75 = 15,
    ClearBatchScope101 = 16,
    SetShadingRate = 17,
    SetShadingRateImage = 18,
    ListConfig131 = 19,
    ListConfig132 = 20,
    SetSampleMask64 = 21,
    SetDescriptorHeaps = 22,
    // pipeline and root arguments
    SetPipelineState = 30,
    SetGraphicsRootSignature = 31,
    SetComputeRootSignature = 32,
    SetRootTable = 33,
    SetRootConstants = 34,
    SetRootView = 35,
    IASetPrimitiveTopology = 41,
    RSSetViewports = 42,
    RSSetScissorRects = 43,
    OMSetBlendFactor = 44,
    OMSetStencilRef = 45,
    IASetIndexBuffer = 46,
    IASetVertexBuffers = 47,
    DlssRrCapture = 48,
    RtLocalShadowUnpack = 49,
    // copies
    CopyBufferRegion = 50,
    CopyBufferToImage = 51,
    CopyImageToBuffer = 52,
    CopyImage = 53,
    CopyMemory = 54,
    CopyBack = 55,
    RtOp = 56,
    DlssEvaluate = 57,
    WriteQword = 58, // slot 72 flag 0: 64-bit bottom-of-pipe marker write
    SetRenderPassId = 59,
    // GPU work
    DrawInstanced = 60,
    DrawIndexedInstanced = 61,
    Dispatch = 62,
    ExecuteIndirect = 63,
    DispatchMesh = 64,
};

inline constexpr CmdOp kCmdOpDlssEvaluate = CmdOp::DlssEvaluate;
inline constexpr CmdOp kCmdOpDlssRrCapture = CmdOp::DlssRrCapture;
inline constexpr CmdOp kCmdOpRtLocalShadowUnpack = CmdOp::RtLocalShadowUnpack;
inline constexpr CmdOp kCmdOpWriteQword = CmdOp::WriteQword;
inline constexpr CmdOp kCmdOpSetRenderPassId = CmdOp::SetRenderPassId;

// ---------------------------------------------------------------- call-time parameter descriptors (plain values)
struct CmdClearRtv {
    HostDescriptor rtv{};
    float color[4]{};
    uint32_t num_rects = 0;
    const D3D12Rect* rects = nullptr;
};
struct CmdClearDsv {
    HostDescriptor dsv{};
    uint32_t clear_flags = 0; // D3D12_CLEAR_FLAG_DEPTH 1, _STENCIL 2
    float depth = 0.0f;
    uint32_t stencil = 0;
    uint32_t num_rects = 0;
    const D3D12Rect* rects = nullptr;
};

// Guest barrier classification passed from d3d12_xs_list.cpp directly to Translator.
enum class CmdBarrierKind : uint8_t {
    EnhancedGlobal = 0, // BarrierX group type 0 / generic full barrier
    EnhancedBuffer = 1, // BarrierX group type 2
    LegacyTransition = 2,
    LegacyAliasing = 3,
    LegacyUav = 4,
};
enum class CmdBarrierResKind : uint8_t {
    Null = 0,
    Buffer = 1,
    Image = 2,
    Unknown = 3,
    Aliased = 4,
};
inline constexpr uint32_t kCmdBarrierFlagHasExtent = 1u << 16;
inline constexpr uint32_t pack_cmd_barrier_aux(CmdBarrierKind kind, CmdBarrierResKind res_kind,
                                               bool has_extent = false) noexcept {
    return static_cast<uint32_t>(kind) | (static_cast<uint32_t>(res_kind) << 8) |
           (has_extent ? kCmdBarrierFlagHasExtent : 0u);
}
inline constexpr CmdBarrierKind unpack_cmd_barrier_kind(uint32_t aux) noexcept {
    return static_cast<CmdBarrierKind>(aux & 0xFFu);
}
inline constexpr CmdBarrierResKind unpack_cmd_barrier_res_kind(uint32_t aux) noexcept {
    return static_cast<CmdBarrierResKind>((aux >> 8) & 0xFFu);
}

struct CmdBarrier {
    uint32_t aux = 0; // pack_cmd_barrier_aux(CmdBarrierKind, CmdBarrierResKind, has_extent)
    uint32_t sync_before = 0, sync_after = 0, access_before = 0, access_after = 0;
    uint64_t address = 0;
    uint64_t size = 0;
};
struct CmdImageBarrier {
    uint32_t aux = 0; // bit 0: enhanced, bit 1: DISCARD
    Image* image = nullptr;
    uint32_t sync_before = 0, sync_after = 0, access_before = 0, access_after = 0;
    uint32_t layout_before = 0, layout_after = 0;
    uint32_t first_mip = 0, mip_count = 0, first_layer = 0, layer_count = 0, first_plane = 0, plane_count = 0;
};
struct CmdWriteDword {
    uint32_t slot = 71;
    uint64_t address = 0;
    uint32_t value = 0;
    uint32_t mode = 0;
};
struct CmdWriteQword {
    uint32_t slot = 72;
    uint64_t address = 0;
    uint64_t value = 0;
    uint32_t mode = 0;
};
struct CmdWriteTimestamp {
    uint64_t address = 0;
};
struct CmdWaitMemory {
    uint32_t selector = 7;
    uint64_t address = 0;
    uint64_t datum = 0;
    uint32_t flags = 0;
    uint64_t caller = 0;
};

// `aux` bit flags for CmdCopyImage and CmdCopyBufferImage.
inline constexpr uint16_t kCopyAuxWholeResource = 1u << 0; // CopyResource (every subresource)
inline constexpr uint16_t kCopyAuxDstShrunkDesc = 1u << 1; // destination (or image side) used a shrunk guest desc
inline constexpr uint16_t kCopyAuxSrcShrunkDesc = 1u << 2; // source used a shrunk guest desc
inline constexpr uint16_t kCopyAuxBoxed = 1u << 3;         // sub-mip region copy (non-full mip write/read)

struct CmdCopyBufferImage {
    uint32_t aux = 0;
    Image* image = nullptr;
    uint64_t buffer_address = 0;
    uint32_t buffer_row_pitch = 0;
    uint32_t buffer_format = 0;
    uint32_t buffer_width = 0, buffer_height = 0, buffer_depth = 0;
    uint32_t mip = 0, layer = 0, aspect = 0;
    int32_t x = 0, y = 0, z = 0;
    uint32_t w = 0, h = 0, d = 0;
};
struct CmdCopyImage {
    uint32_t aux = 0;
    Image* dst = nullptr;
    Image* src = nullptr;
    uint32_t dst_mip = 0, dst_layer = 0, src_mip = 0, src_layer = 0;
    int32_t dx = 0, dy = 0, dz = 0, sx = 0, sy = 0, sz = 0;
    uint32_t w = 0, h = 0, d = 0;
    uint32_t aspects = 0;
};
struct CmdDraw {
    uint32_t slot = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
};
struct CmdExecuteIndirect {
    void* signature = nullptr;
    uint64_t arg_address = 0;
    uint64_t count_address = 0;
    uint32_t max_count = 0;
};

// ---------------------------------------------------------------- the game's cursor: one no-access page per list
class GuardPages {
  public:
    // Installs the fault handler (chained to the previous one). Idempotent.
    static void install();
    // A page no thread can read or write, attributed to `list` in the fault message.
    static uint8_t* acquire(const void* list);
    static void release(uint8_t* page);
    static bool contains(uint64_t addr) noexcept;
};

} // namespace host::gfx
