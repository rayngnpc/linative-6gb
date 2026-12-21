#pragma once

// Win64 / Xbox Series D3D12, DXGI, and XG ABI definitions verified against title.exe.
// No <windows.h> dependency; every struct layout and vtable slot matches the executable's call sites.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

#include "loader/import_registry.h"

namespace host::gfx {

#define GFX_MS_ABI __attribute__((ms_abi))

// Standard HRESULT values
inline constexpr int32_t kS_OK = 0x00000000;
inline constexpr int32_t kS_FALSE = 0x00000001;
inline constexpr int32_t kE_NOTIMPL = static_cast<int32_t>(0x80004001u);
inline constexpr int32_t kE_NOINTERFACE = static_cast<int32_t>(0x80004002u);
inline constexpr int32_t kE_POINTER = static_cast<int32_t>(0x80004003u);
inline constexpr int32_t kE_FAIL = static_cast<int32_t>(0x80004005u);
inline constexpr int32_t kE_OUTOFMEMORY = static_cast<int32_t>(0x8007000Eu);
inline constexpr int32_t kE_INVALIDARG = static_cast<int32_t>(0x80070057u);
inline constexpr int32_t kDXGI_ERROR_MORE_DATA = static_cast<int32_t>(0x887A0003u);

// ---------------------------------------------------------------- GUIDs (verified from .rdata in title)
struct Guid {
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];

    bool operator==(const Guid& o) const noexcept { return std::memcmp(this, &o, sizeof(Guid)) == 0; }
};
static_assert(sizeof(Guid) == 16);

inline constexpr Guid kIID_IUnknown = {0x00000000, 0x0000, 0x0000, {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
inline constexpr Guid kIID_ID3D12Device = {
    0x189819F1, 0x1DB6, 0x4B57, {0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7}};
inline constexpr Guid kIID_ID3D12Device11 = {// 0x1461e0638
                                             0x5405C344,
                                             0xD457,
                                             0x444E,
                                             {0xB4, 0xDD, 0x23, 0x66, 0xE4, 0x5A, 0xEE, 0x39}};
inline constexpr Guid kIID_ID3D12DescriptorHeap = {// 0x1461e0628
                                                   0x8EFB471D,
                                                   0x616C,
                                                   0x4F49,
                                                   {0x90, 0xF7, 0x12, 0x7B, 0xB7, 0x63, 0xFA, 0x51}};
inline constexpr Guid kIID_ID3D12CommandQueue = {// 0x1461e0648
                                                 0x0EC870A6,
                                                 0x5D7E,
                                                 0x4C22,
                                                 {0x8C, 0xFC, 0x5B, 0xAA, 0xE0, 0x76, 0x16, 0xED}};
inline constexpr Guid kIID_ID3D12CommandAllocator = {// 0x1461e0658
                                                     0x6102DEE4,
                                                     0xAF59,
                                                     0x4B09,
                                                     {0xB9, 0x99, 0xB4, 0x4D, 0x73, 0xF0, 0x9B, 0x24}};
inline constexpr Guid kIID_XboxGraphicsCommandList = {// 0x1461e0668
                                                      0xC3827890,
                                                      0x4024,
                                                      0x474C,
                                                      {0x98, 0xCF, 0x64, 0x5B, 0x51, 0xDC, 0x48, 0x74}};
inline constexpr Guid kIID_ID3D12GraphicsCommandList = {
    0x5B160D0F, 0xAC1B, 0x4185, {0x8B, 0xA8, 0xB3, 0xAE, 0x42, 0xA5, 0xA4, 0x55}};
inline constexpr Guid kIID_ID3D12PipelineState = {// 0x1461e06b8
                                                  0x765A30F3,
                                                  0xF624,
                                                  0x4C6F,
                                                  {0xA8, 0x28, 0xAC, 0xE9, 0x48, 0x62, 0x24, 0x45}};
inline constexpr Guid kIID_ID3D12RootSignature = {// 0x1461e06c8
                                                  0xC54A6B66,
                                                  0x72DF,
                                                  0x4EE8,
                                                  {0x8B, 0xE5, 0xA9, 0x46, 0xA1, 0x42, 0x92, 0x14}};
inline constexpr Guid kIID_ID3D12Fence = {// 0x1461e0618
                                          0x0A753DCF,
                                          0xC4D8,
                                          0x4B91,
                                          {0xAD, 0xF6, 0xBE, 0x5A, 0x60, 0xD9, 0x5A, 0x76}};
inline constexpr Guid kIID_ID3D12QueryHeap = {// 0x1461e06f8
                                              0x0D9658AE,
                                              0xED45,
                                              0x469E,
                                              {0xA6, 0x1D, 0x97, 0x0E, 0xC5, 0x83, 0xCA, 0xB4}};
inline constexpr Guid kIID_ID3D12Resource = {// 0x1463fa690
                                             0x696442BE,
                                             0xA72E,
                                             0x4059,
                                             {0xBC, 0x79, 0x5B, 0x5C, 0x98, 0x04, 0x0F, 0xAD}};
inline constexpr Guid kIID_ID3D12CommandSignature = {
    0xC36A797C, 0xEC80, 0x4F0A, {0x89, 0x85, 0xA7, 0xB2, 0x47, 0x50, 0x98, 0xD1}};
inline constexpr Guid kIID_IDXGIDevice = {// 0x1461ece88
                                          0x54EC77FA,
                                          0x1377,
                                          0x44E6,
                                          {0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C}};
inline constexpr Guid kIID_ID3D12RootSignatureDeserializer = {// amd_fidelityfx_upscaler_xbox.dll 0x180048320
                                                              0x34AB647B,
                                                              0x3CC8,
                                                              0x46AC,
                                                              {0x84, 0x1B, 0xC0, 0x96, 0x56, 0x45, 0xC0, 0x46}};
inline constexpr Guid kIID_ID3D12VersionedRootSignatureDeserializer = {
    0x7F91CE67, 0x090C, 0x4BB7, {0xB7, 0x8E, 0xED, 0x8F, 0xF2, 0xE3, 0x1D, 0xA0}};

// ---------------------------------------------------------------- Loud-stop infrastructure
using CallerDescriber = std::function<std::string(uint64_t)>;
void set_caller_describer(CallerDescriber fn);
[[noreturn]] void stop_loudly(const char* what, uint64_t caller_rip);
[[noreturn]] void stop_loudly_reason(const char* component, const char* why, const char* what, uint64_t caller_rip);
[[noreturn]] void stop_unimplemented_slot(const char* iface_name, uint32_t slot, uint64_t caller_rip);
[[noreturn]] void stop_deferred_feature(const char* feature, const char* slice, uint64_t caller_rip);

// Template thunk for every unimplemented vtable slot so any unexpected COM call stops loudly with exact slot number.
template <const char* IfaceName, uint32_t Slot> GFX_MS_ABI void unimplemented_slot_thunk() {
    uint64_t rip = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    stop_unimplemented_slot(IfaceName, Slot, rip);
}

template <const char* IfaceName, size_t N, size_t... Is>
inline std::array<void*, N> make_unimplemented_vtable_impl(std::index_sequence<Is...>) {
    return {reinterpret_cast<void*>(&unimplemented_slot_thunk<IfaceName, static_cast<uint32_t>(Is)>)...};
}

template <const char* IfaceName, size_t N> inline std::array<void*, N> make_unimplemented_vtable() {
    return make_unimplemented_vtable_impl<IfaceName, N>(std::make_index_sequence<N>{});
}

// ---------------------------------------------------------------- D3D12 / Xbox ABI Structs

// D3D12XBOX_CREATE_DEVICE_PARAMETERS (0x50 bytes, align 8; GDK Scarlett d3d12_xs.h; game writes at
// 0x14247857e-0x1424785ad)
struct D3D12XboxCreateDeviceParams {
    uint32_t version;                                 // +0x00: Version (0x20004)
    uint32_t process_debug_flags;                     // +0x04: ProcessDebugFlags (D3D12XBOX_PROCESS_DEBUG_FLAGS, 0)
    uint32_t ring_buffer_bytes;                       // +0x08: GraphicsCommandQueueRingSizeBytes (0x100000)
    uint32_t pad_0c;                                  // +0x0c: alignment padding
    uint64_t offchip_tessellation_buffer;             // +0x10: pOffchipTessellationBuffer (D3D12_GPU_VIRTUAL_ADDRESS)
    uint32_t graphics_scratch_memory_size_bytes;      // +0x18: GraphicsScratchMemorySizeBytes
    uint32_t compute_scratch_memory_size_bytes;       // +0x1c: ComputeScratchMemorySizeBytes
    uint32_t disable_geometry_shader_allocations;     // +0x20: DisableGeometryShaderAllocations (byte 0x14a943957)
    uint32_t disable_tessellation_shader_allocations; // +0x24: DisableTessellationShaderAllocations (byte 0x14a943958)
    uint32_t disable_dxr;                             // +0x28: DisableDXR (1; game uses XboxBvhBuilder.dll)
    uint32_t disable_automatic_dpbb_break_batch_events;  // +0x2c: DisableAutomaticDPBBBreakBatchEvents
    uint64_t dxr_stack_buffer;                           // +0x30: pDXRStackBuffer (D3D12_GPU_VIRTUAL_ADDRESS)
    uint32_t dxr_stack_buffer_override_size_bytes;       // +0x38: DXRStackBufferOverrideSizeBytes
    uint32_t create_device_flags;                        // +0x3c: CreateDeviceFlags (0x20 = NO_RUNTIME_COMPILATION)
    uint32_t auto_hdr_paper_white_level_nits;            // +0x40: AutoHDRPaperWhiteLevelNits
    uint32_t disable_automatic_command_segment_chaining; // +0x44: DisableAutomaticCommandSegmentChaining
    uint32_t amplification_shader_indirect_args_bytes;   // +0x48: AmplificationShaderIndirectArgsBufferSize
    uint32_t amplification_shader_payload_bytes;         // +0x4c: AmplificationShaderPayloadBufferSize
};
static_assert(sizeof(D3D12XboxCreateDeviceParams) == 0x50);
static_assert(alignof(D3D12XboxCreateDeviceParams) == 8);
static_assert(offsetof(D3D12XboxCreateDeviceParams, offchip_tessellation_buffer) == 0x10);
static_assert(offsetof(D3D12XboxCreateDeviceParams, disable_geometry_shader_allocations) == 0x20);
static_assert(offsetof(D3D12XboxCreateDeviceParams, disable_tessellation_shader_allocations) == 0x24);
static_assert(offsetof(D3D12XboxCreateDeviceParams, disable_dxr) == 0x28);
static_assert(offsetof(D3D12XboxCreateDeviceParams, dxr_stack_buffer) == 0x30);
static_assert(offsetof(D3D12XboxCreateDeviceParams, create_device_flags) == 0x3c);
static_assert(offsetof(D3D12XboxCreateDeviceParams, auto_hdr_paper_white_level_nits) == 0x40);
static_assert(offsetof(D3D12XboxCreateDeviceParams, amplification_shader_indirect_args_bytes) == 0x48);
static_assert(offsetof(D3D12XboxCreateDeviceParams, amplification_shader_payload_bytes) == 0x4c);

struct D3D12CommandQueueDesc {
    uint32_t type;      // 0=DIRECT, 2=COMPUTE, 3=COPY
    int32_t priority;   // 0
    uint32_t flags;     // 0..3 on console compute queues
    uint32_t node_mask; // 0 or 1
};
static_assert(sizeof(D3D12CommandQueueDesc) == 16);

struct D3D12XboxCommandListDesc {
    uint32_t type;      // 0=DIRECT, 2=COMPUTE, 3=COPY
    uint32_t flags;     // 2 or 6 (read at 0x1417f6cf0)
    uint32_t node_mask; // 1
    uint32_t reserved;  // 0
};
static_assert(sizeof(D3D12XboxCommandListDesc) == 16);

struct D3D12DescriptorHeapDesc {
    uint32_t type;            // 0=CBV_SRV_UAV, 1=SAMPLER, 2=RTV, 3=DSV, 4=SAMPLER_UNBOUNDED
    uint32_t num_descriptors; // count
    uint32_t flags;           // 0=NONE, 1=SHADER_VISIBLE
    uint32_t node_mask;       // 1
};
static_assert(sizeof(D3D12DescriptorHeapDesc) == 16);

struct D3D12HeapProperties {
    uint32_t type;                   // 1=DEFAULT, 2=UPLOAD, 3=READBACK, 4=CUSTOM
    uint32_t cpu_page_property;      // 0=UNKNOWN, 1=NOT_AVAILABLE, 2=WRITE_COMBINE, 3=WRITE_BACK
    uint32_t memory_pool_preference; // 0=UNKNOWN, 1=L0, 2=L1
    uint32_t creation_node_mask;
    uint32_t visible_node_mask;
};
static_assert(sizeof(D3D12HeapProperties) == 20);

struct D3D12ResourceAllocationInfo {
    uint64_t size_in_bytes;
    uint64_t alignment;
};
static_assert(sizeof(D3D12ResourceAllocationInfo) == 16);

struct D3D12SampleDesc {
    uint32_t count;
    uint32_t quality;
};
static_assert(sizeof(D3D12SampleDesc) == 8);

// Matches both public D3D12_RESOURCE_DESC (0x34/0x38 bytes) and XG_RESOURCE_DESC (0x38 bytes, Q24)
struct D3D12ResourceDesc {
    uint32_t dimension; // 1=BUFFER, 2=TEXTURE1D, 3=TEXTURE2D, 4=TEXTURE3D
    uint32_t pad0;
    uint64_t alignment;
    uint64_t width;
    uint32_t height;
    uint16_t depth_or_array_size;
    uint16_t mip_levels;
    uint32_t format; // DXGI_FORMAT
    D3D12SampleDesc sample_desc;
    uint32_t layout; // 0=UNKNOWN, 1=ROW_MAJOR, 0x100..0x10a console swizzle modes
    uint32_t flags;  // D3D12_RESOURCE_FLAGS / XG MiscFlags
    uint32_t pad1;
};
static_assert(sizeof(D3D12ResourceDesc) == 0x38);
static_assert(offsetof(D3D12ResourceDesc, width) == 0x10);
static_assert(offsetof(D3D12ResourceDesc, height) == 0x18);
static_assert(offsetof(D3D12ResourceDesc, depth_or_array_size) == 0x1c);
static_assert(offsetof(D3D12ResourceDesc, mip_levels) == 0x1e);
static_assert(offsetof(D3D12ResourceDesc, format) == 0x20);
static_assert(offsetof(D3D12ResourceDesc, sample_desc) == 0x24);
static_assert(offsetof(D3D12ResourceDesc, layout) == 0x2c);
static_assert(offsetof(D3D12ResourceDesc, flags) == 0x30);

struct D3D12ClearValue {
    uint32_t format;
    union {
        float color[4];
        struct {
            float depth;
            uint8_t stencil;
        } depth_stencil;
    };
};
static_assert(sizeof(D3D12ClearValue) == 20);

struct D3D12ConstantBufferViewDesc {
    uint64_t buffer_location;
    uint32_t size_in_bytes;
};
static_assert(sizeof(D3D12ConstantBufferViewDesc) == 16);

// View descriptions: the public D3D12 layouts (the console API is a superset; the game builds these on the stack).
// D3D12_SHADER_RESOURCE_VIEW_DESC (0x28 bytes): dimension 1 buffer, 2/3 tex1D(array), 4/5 tex2D(array),
// 6/7 tex2DMS(array), 8 tex3D, 9 cube, 10 cube array, 11 acceleration structure.
struct D3D12ShaderResourceViewDesc {
    uint32_t format;
    uint32_t view_dimension;
    uint32_t component_mapping;
    uint32_t pad_0c;
    union {
        struct {
            uint64_t first_element;
            uint32_t num_elements;
            uint32_t structure_byte_stride;
            uint32_t flags; // 1 = RAW
        } buffer;
        struct {
            uint32_t most_detailed_mip;
            uint32_t mip_levels;
            uint32_t first_array_slice; // tex1D/2D array; tex2D: plane slice; tex3D/cube: min LOD clamp
            uint32_t array_size;
            uint32_t plane_slice; // tex2D array
            float min_lod_clamp;
        } tex;
        struct {
            uint64_t location;
        } acceleration_structure;
    };
};
static_assert(sizeof(D3D12ShaderResourceViewDesc) == 0x28);
static_assert(offsetof(D3D12ShaderResourceViewDesc, buffer) == 0x10);

// D3D12_UNORDERED_ACCESS_VIEW_DESC (0x28 bytes): dimension 1 buffer, 2/3 tex1D(array), 4/5 tex2D(array), 8 tex3D.
struct D3D12UnorderedAccessViewDesc {
    uint32_t format;
    uint32_t view_dimension;
    union {
        struct {
            uint64_t first_element;
            uint32_t num_elements;
            uint32_t structure_byte_stride;
            uint64_t counter_offset;
            uint32_t flags; // 1 = RAW
            uint32_t pad;
        } buffer;
        struct {
            uint32_t mip_slice;
            uint32_t first_array_slice; // tex2D: plane slice; tex3D: first W slice
            uint32_t array_size;        // tex3D: W size
            uint32_t plane_slice;
        } tex;
    };
};
static_assert(sizeof(D3D12UnorderedAccessViewDesc) == 0x28);
static_assert(offsetof(D3D12UnorderedAccessViewDesc, buffer) == 0x08);

// D3D12_RENDER_TARGET_VIEW_DESC (0x18 bytes): dimension 1 buffer, 2/3 tex1D(array), 4/5 tex2D(array),
// 6/7 tex2DMS(array), 8 tex3D.
struct D3D12RenderTargetViewDesc {
    uint32_t format;
    uint32_t view_dimension;
    union {
        struct {
            uint64_t first_element;
            uint32_t num_elements;
        } buffer;
        struct {
            uint32_t mip_slice;         // tex2DMS array: first array slice
            uint32_t first_array_slice; // tex2D: plane slice; tex3D: first W slice; tex2DMS array: array size
            uint32_t array_size;        // tex3D: W size
            uint32_t plane_slice;
        } tex;
    };
};
static_assert(sizeof(D3D12RenderTargetViewDesc) == 0x18);

// D3D12_DEPTH_STENCIL_VIEW_DESC (0x18 bytes): dimension 1/2 tex1D(array), 3/4 tex2D(array), 5/6 tex2DMS(array).
struct D3D12DepthStencilViewDesc {
    uint32_t format;
    uint32_t view_dimension;
    uint32_t flags;     // 1 read-only depth, 2 read-only stencil
    uint32_t mip_slice; // tex2DMS array: first array slice
    uint32_t first_array_slice;
    uint32_t array_size;
};
static_assert(sizeof(D3D12DepthStencilViewDesc) == 0x18);

// D3D12_DSV_FLAGS (Scarlett d3d12_xs.h:16524)
inline constexpr uint32_t kDsvFlagNone = 0u;
inline constexpr uint32_t kDsvFlagReadOnlyDepth = 1u;
inline constexpr uint32_t kDsvFlagReadOnlyStencil = 2u;
inline constexpr uint32_t kDsvFlagMask = kDsvFlagReadOnlyDepth | kDsvFlagReadOnlyStencil;

struct D3D12Rect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
};
static_assert(sizeof(D3D12Rect) == 16);

struct D3D12Viewport {
    float top_left_x;
    float top_left_y;
    float width;
    float height;
    float min_depth;
    float max_depth;
};
static_assert(sizeof(D3D12Viewport) == 24);

struct D3D12VertexBufferView {
    uint64_t buffer_location;
    uint32_t size_in_bytes;
    uint32_t stride_in_bytes;
};
static_assert(sizeof(D3D12VertexBufferView) == 16);

struct D3D12IndexBufferView {
    uint64_t buffer_location;
    uint32_t size_in_bytes;
    uint32_t format; // 0x2a = R32_UINT, 0x39 = R16_UINT
};
static_assert(sizeof(D3D12IndexBufferView) == 16);

struct D3D12Range {
    uint64_t begin;
    uint64_t end;
};
static_assert(sizeof(D3D12Range) == 16);

struct D3D12QueryHeapDesc {
    uint32_t type; // 0=OCCLUSION, 1=TIMESTAMP, 2=PIPELINE_STATISTICS
    uint32_t count;
    uint32_t node_mask;
};
static_assert(sizeof(D3D12QueryHeapDesc) == 12);

struct D3D12CommandSignatureDesc {
    uint32_t byte_stride;
    uint32_t num_argument_descs;
    const void* argument_descs;
    uint32_t node_mask;
};
static_assert(sizeof(D3D12CommandSignatureDesc) == 24);

struct D3D12PipelineStateStreamDesc {
    uint64_t size_in_bytes;
    void* stream;
};
static_assert(sizeof(D3D12PipelineStateStreamDesc) == 16);

struct D3D12ShaderBytecode {
    const void* shader_bytecode;
    uint64_t bytecode_length;
};
static_assert(sizeof(D3D12ShaderBytecode) == 16);

struct D3D12CachedPipelineState {
    const void* cached_blob;
    uint64_t cached_blob_size_in_bytes;
};
static_assert(sizeof(D3D12CachedPipelineState) == 16);

// Compute pipeline desc (Device slot 62 at 0x14247fe66)
struct D3D12ComputePipelineStateDesc {
    void* root_signature;                // +0x00
    D3D12ShaderBytecode cs;              // +0x08
    uint32_t node_mask;                  // +0x18
    uint32_t pad_1c;                     // +0x1c
    D3D12CachedPipelineState cached_pso; // +0x20
    uint32_t flags;                      // +0x30
    uint32_t pad_34;                     // +0x34
};
static_assert(sizeof(D3D12ComputePipelineStateDesc) == 0x38);
static_assert(offsetof(D3D12ComputePipelineStateDesc, cs) == 0x08);
static_assert(offsetof(D3D12ComputePipelineStateDesc, node_mask) == 0x18);
static_assert(offsetof(D3D12ComputePipelineStateDesc, flags) == 0x30);

// Graphics pipeline subobject structs (verified in 0x2b0 stream at 0x14086f090)
struct D3D12RenderTargetBlendDesc {
    int32_t blend_enable;
    int32_t logic_op_enable;
    uint32_t src_blend;
    uint32_t dest_blend;
    uint32_t blend_op;
    uint32_t src_blend_alpha;
    uint32_t dest_blend_alpha;
    uint32_t blend_op_alpha;
    uint32_t logic_op;
    uint8_t render_target_write_mask;
    uint8_t pad[3];
};
static_assert(sizeof(D3D12RenderTargetBlendDesc) == 40);

struct D3D12BlendDesc {
    int32_t alpha_to_coverage_enable;
    int32_t independent_blend_enable;
    D3D12RenderTargetBlendDesc render_target[8];
};
static_assert(sizeof(D3D12BlendDesc) == 0x148);

struct D3D12RasterizerDesc {
    uint32_t fill_mode; // 2=WIREFRAME, 3=SOLID
    uint32_t cull_mode; // 1=NONE, 2=FRONT, 3=BACK
    int32_t front_counter_clockwise;
    int32_t depth_bias;
    float depth_bias_clamp;
    float slope_scaled_depth_bias;
    int32_t depth_clip_enable;
    int32_t multisample_enable;
    int32_t antialiased_line_enable;
    uint32_t forced_sample_count;
    uint32_t conservative_raster;
};
static_assert(sizeof(D3D12RasterizerDesc) == 44);

struct D3D12DepthStencilOpDesc {
    uint32_t stencil_fail_op;
    uint32_t stencil_depth_fail_op;
    uint32_t stencil_pass_op;
    uint32_t stencil_func;
};
static_assert(sizeof(D3D12DepthStencilOpDesc) == 16);

struct D3D12DepthStencilDesc {
    int32_t depth_enable;
    uint32_t depth_write_mask; // 0=ZERO, 1=ALL
    uint32_t depth_func;
    int32_t stencil_enable;
    uint8_t stencil_read_mask;
    uint8_t stencil_write_mask;
    uint8_t pad[2];
    D3D12DepthStencilOpDesc front_face;
    D3D12DepthStencilOpDesc back_face;
};
static_assert(sizeof(D3D12DepthStencilDesc) == 52);

struct D3D12DepthStencilDesc1 {
    int32_t depth_enable;
    uint32_t depth_write_mask;
    uint32_t depth_func;
    int32_t stencil_enable;
    uint8_t stencil_read_mask;
    uint8_t stencil_write_mask;
    uint8_t pad[2];
    D3D12DepthStencilOpDesc front_face;
    D3D12DepthStencilOpDesc back_face;
    int32_t depth_bounds_test_enable;
};
static_assert(sizeof(D3D12DepthStencilDesc1) == 56);

struct D3D12InputElementDesc {
    const char* semantic_name;
    uint32_t semantic_index;
    uint32_t format; // DXGI_FORMAT
    uint32_t input_slot;
    uint32_t aligned_byte_offset;
    uint32_t input_slot_class; // 0=PER_VERTEX, 1=PER_INSTANCE
    uint32_t instance_data_step_rate;
};
static_assert(sizeof(D3D12InputElementDesc) == 32);

struct D3D12InputLayoutDesc {
    const D3D12InputElementDesc* input_element_descs;
    uint32_t num_elements;
    uint32_t pad;
};
static_assert(sizeof(D3D12InputLayoutDesc) == 16);

struct D3D12RtFormatArray {
    uint32_t rt_formats[8];
    uint32_t num_render_targets;
};
static_assert(sizeof(D3D12RtFormatArray) == 36);

// CopyTextureRegion structs (List slot 85 at 0x1404f4574, 0x1404f49b7; built by grcTexture_BuildCopyLocation
// 0x14555e9e0)
struct D3D12SubresourceFootprint {
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t row_pitch;
};
static_assert(sizeof(D3D12SubresourceFootprint) == 20);

struct D3D12PlacedSubresourceFootprint {
    uint64_t offset;
    D3D12SubresourceFootprint footprint;
    uint32_t pad;
};
static_assert(sizeof(D3D12PlacedSubresourceFootprint) == 32);

struct D3D12TextureCopyLocation {
    void* resource;
    uint32_t type; // 0=SUBRESOURCE_INDEX, 1=PLACED_FOOTPRINT
    uint32_t pad;
    union {
        D3D12PlacedSubresourceFootprint placed_footprint;
        uint32_t subresource_index;
    };
};
static_assert(sizeof(D3D12TextureCopyLocation) == 48);
static_assert(offsetof(D3D12TextureCopyLocation, placed_footprint) == 0x10);

struct D3D12Box {
    uint32_t left;
    uint32_t top;
    uint32_t front;
    uint32_t right;
    uint32_t bottom;
    uint32_t back;
};
static_assert(sizeof(D3D12Box) == 24);

// Unified 64-byte view desc passed to Device slots 70 (CreateSrvAtAddress) & 71 (CreateUavAtAddress)
// Verified at 0x144d9de00, 0x144ecc81b, 0x140a71ed5: standard D3D12 view desc at +0x00..+0x27, GPU VA at +0x28.
struct D3D12XboxAddressViewDesc {
    uint32_t format;                    // +0x00: DXGI_FORMAT
    uint32_t view_dimension;            // +0x04: D3D12_SRV_DIMENSION / D3D12_UAV_DIMENSION
    uint32_t shader4_component_mapping; // +0x08 (SRV) or buffer/tex word0 (UAV)
    uint32_t view_words[7];             // +0x0c..+0x27
    uint64_t gpu_va;                    // +0x28: guest GPU virtual address
    uint64_t reserved_30[2];            // +0x30..+0x3f
};
static_assert(sizeof(D3D12XboxAddressViewDesc) == 0x40);
static_assert(offsetof(D3D12XboxAddressViewDesc, gpu_va) == 0x28);

// Root signature 1.0 & 1.1 structures (D3D12SerializeVersionedRootSignature & D3D12CreateRootSignatureDeserializer)
struct D3D12DescriptorRange {
    uint32_t range_type; // 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER
    uint32_t num_descriptors;
    uint32_t base_shader_register;
    uint32_t register_space;
    uint32_t offset_in_descriptors_from_table_start;
};
static_assert(sizeof(D3D12DescriptorRange) == 20);

struct D3D12RootDescriptorTable {
    uint32_t num_descriptor_ranges;
    const D3D12DescriptorRange* descriptor_ranges;
};
static_assert(sizeof(D3D12RootDescriptorTable) == 16);

struct D3D12RootDescriptor {
    uint32_t shader_register;
    uint32_t register_space;
};
static_assert(sizeof(D3D12RootDescriptor) == 8);

struct D3D12DescriptorRange1 {
    uint32_t range_type; // 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER
    uint32_t num_descriptors;
    uint32_t base_shader_register;
    uint32_t register_space;
    uint32_t flags;
    uint32_t offset_in_descriptors_from_table_start;
};
static_assert(sizeof(D3D12DescriptorRange1) == 24);

struct D3D12RootDescriptorTable1 {
    uint32_t num_descriptor_ranges;
    const D3D12DescriptorRange1* descriptor_ranges;
};

struct D3D12RootConstants {
    uint32_t shader_register;
    uint32_t register_space;
    uint32_t num_32bit_values;
};

struct D3D12RootDescriptor1 {
    uint32_t shader_register;
    uint32_t register_space;
    uint32_t flags;
};

struct D3D12RootParameter {
    uint32_t parameter_type; // 0=TABLE, 1=32BIT_CONSTANTS, 2=CBV, 3=SRV, 4=UAV
    union {
        D3D12RootDescriptorTable descriptor_table;
        D3D12RootConstants constants;
        D3D12RootDescriptor descriptor;
    };
    uint32_t shader_visibility;
};
static_assert(sizeof(D3D12RootParameter) == 32);

struct D3D12RootParameter1 {
    uint32_t parameter_type; // 0=TABLE, 1=32BIT_CONSTANTS, 2=CBV, 3=SRV, 4=UAV
    union {
        D3D12RootDescriptorTable1 descriptor_table;
        D3D12RootConstants constants;
        D3D12RootDescriptor1 descriptor;
    };
    uint32_t shader_visibility;
};
static_assert(sizeof(D3D12RootParameter1) == 32);

struct D3D12StaticSamplerDesc {
    uint32_t filter;
    uint32_t address_u;
    uint32_t address_v;
    uint32_t address_w;
    float mip_lod_bias;
    uint32_t max_anisotropy;
    uint32_t comparison_func;
    uint32_t border_color;
    float min_lod;
    float max_lod;
    uint32_t shader_register;
    uint32_t register_space;
    uint32_t shader_visibility;
};
static_assert(sizeof(D3D12StaticSamplerDesc) == 0x34);

struct D3D12RootSignatureDesc {
    uint32_t num_parameters;
    const D3D12RootParameter* parameters;
    uint32_t num_static_samplers;
    const D3D12StaticSamplerDesc* static_samplers;
    uint32_t flags;
};
static_assert(sizeof(D3D12RootSignatureDesc) == 40);

struct D3D12RootSignatureDesc1 {
    uint32_t num_parameters;
    const D3D12RootParameter1* parameters;
    uint32_t num_static_samplers;
    const D3D12StaticSamplerDesc* static_samplers;
    uint32_t flags;
};
static_assert(sizeof(D3D12RootSignatureDesc1) == 40);

struct D3D12VersionedRootSignatureDesc {
    uint32_t version; // 1 = 1.0, 2 = 1.1
    uint32_t pad;
    union {
        D3D12RootSignatureDesc desc_1_0;
        D3D12RootSignatureDesc1 desc_1_1;
    };
};
static_assert(sizeof(D3D12VersionedRootSignatureDesc) == 0x30);
static_assert(offsetof(D3D12VersionedRootSignatureDesc, desc_1_1) == 0x08);
static_assert(offsetof(D3D12VersionedRootSignatureDesc, desc_1_1) + offsetof(D3D12RootSignatureDesc1, flags) == 0x28);

// Enhanced barriers (List slot 146, public D3D12_BARRIER_GROUP layout)
struct D3D12GlobalBarrier {
    uint32_t sync_before;
    uint32_t sync_after;
    uint32_t access_before;
    uint32_t access_after;
};
static_assert(sizeof(D3D12GlobalBarrier) == 16);

struct D3D12BarrierSubresourceRange {
    uint32_t index_or_first_mip_level;
    uint32_t num_mip_levels;
    uint32_t first_array_slice;
    uint32_t num_array_slices;
    uint32_t first_plane;
    uint32_t num_planes;
};
static_assert(sizeof(D3D12BarrierSubresourceRange) == 24);

struct D3D12TextureBarrier {
    uint32_t sync_before;
    uint32_t sync_after;
    uint32_t access_before;
    uint32_t access_after;
    uint32_t layout_before;
    uint32_t layout_after;
    void* resource;
    D3D12BarrierSubresourceRange subresources;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(D3D12TextureBarrier) == 64);

struct D3D12BufferBarrier {
    uint32_t sync_before;
    uint32_t sync_after;
    uint32_t access_before;
    uint32_t access_after;
    void* resource;
    uint64_t offset;
    uint64_t size;
};
static_assert(sizeof(D3D12BufferBarrier) == 40);

struct D3D12BarrierGroup {
    uint32_t type; // 0=GLOBAL, 1=TEXTURE, 2=BUFFER
    uint32_t num_barriers;
    union {
        const D3D12GlobalBarrier* global_barriers;
        const D3D12TextureBarrier* texture_barriers;
        const D3D12BufferBarrier* buffer_barriers;
    };
};
static_assert(sizeof(D3D12BarrierGroup) == 16);

// Legacy resource barrier (List slot 26)
struct D3D12ResourceBarrier {
    uint32_t type; // 0=TRANSITION, 1=ALIASING, 2=UAV
    uint32_t flags;
    union {
        struct {
            void* resource;
            uint32_t subresource;
            uint32_t state_before;
            uint32_t state_after;
        } transition;
        struct {
            void* resource_before;
            void* resource_after;
        } aliasing;
        struct {
            void* resource;
        } uav;
    };
};
static_assert(sizeof(D3D12ResourceBarrier) == 32);

// PresentX plane & params (Q22 field-by-field, read at 0x14248227a-0x142482383)
struct D3D12XboxPresentPlaneParams {
    uint64_t token;            // +0x00: gfx_frame_token
    uint32_t resource_count;   // +0x08: always 1
    uint32_t pad_0c;           // +0x0c
    void* const* pp_resources; // +0x10: pointer to resource pointer(s)
    const D3D12Rect* src_rect; // +0x18: pointer to {0, 0, w, h}
    const float* dst_rect;     // +0x20: pointer to {0.0f, 0.0f, 1.0f, 1.0f}
    uint32_t color_space;      // +0x28: 0 or 0xc
    uint32_t reserved[7];      // +0x2c..0x47
};
static_assert(sizeof(D3D12XboxPresentPlaneParams) == 0x48);
static_assert(offsetof(D3D12XboxPresentPlaneParams, pp_resources) == 0x10);
static_assert(offsetof(D3D12XboxPresentPlaneParams, src_rect) == 0x18);
static_assert(offsetof(D3D12XboxPresentPlaneParams, dst_rect) == 0x20);
static_assert(offsetof(D3D12XboxPresentPlaneParams, color_space) == 0x28);

// SDR gives the picture first. Only swap when the second plane alone carries HDR10.
inline constexpr uint32_t kPresentHdr10 = 0xc;
inline uint32_t present_picture_plane(uint32_t count, const D3D12XboxPresentPlaneParams* planes) noexcept {
    return count == 2 && planes[0].color_space != kPresentHdr10 && planes[1].color_space == kPresentHdr10 ? 1u : 0u;
}

struct D3D12XboxPresentParams {
    uint32_t reserved[6]; // +0x00..0x17
    uint32_t flags;       // +0x18: 1 when record+0x3e == 0
    uint32_t pad_1c;      // +0x1c
};
static_assert(sizeof(D3D12XboxPresentParams) == 0x20);
static_assert(offsetof(D3D12XboxPresentParams, flags) == 0x18);

// Frame statistics entry (Device slot 81, 0x38 = 56 bytes, read at 0x14248272b-0x14248276b)
struct D3D12XboxFrameStatisticsEntry {
    uint32_t event_kind;    // +0x00: 0x1000 (origin) or 0x10000 (present/flip)
    uint32_t reserved_04;   // +0x04
    uint8_t status;         // +0x08: 0 = ok
    uint8_t reserved_09[7]; // +0x09..0x0f
    uint64_t token;         // +0x10: associated frame token
    uint64_t timestamp_qpc; // +0x18: QPC timestamp (read at 0x14248274f)
    uint64_t reserved_20[3];
};
static_assert(sizeof(D3D12XboxFrameStatisticsEntry) == 0x38);
static_assert(offsetof(D3D12XboxFrameStatisticsEntry, status) == 0x08);
static_assert(offsetof(D3D12XboxFrameStatisticsEntry, timestamp_qpc) == 0x18);

// DXGI_MODE_DESC (32 bytes, read at 0x142481da8..0x142481e0b)
struct DxgiRational {
    uint32_t numerator;
    uint32_t denominator;
};
struct DxgiModeDesc {
    uint32_t width;            // +0x00
    uint32_t height;           // +0x04
    DxgiRational refresh_rate; // +0x08 numerator (tested == 120 at 0x142481dfd), +0x0c denominator
    uint32_t format;           // +0x10
    uint32_t scanline_ordering;
    uint32_t scaling;
    uint32_t pad;
};
static_assert(sizeof(DxgiModeDesc) == 0x20);
static_assert(offsetof(DxgiModeDesc, refresh_rate) == 0x08);

// Extended console sampler desc (Device slot 61, 0x6c bytes built at 0x1412b96b0)
struct D3D12XboxSamplerDesc {
    uint32_t flags_or_header; // +0x00
    uint32_t filter_words[5]; // +0x04..+0x17
    uint32_t address_u;       // +0x18
    uint32_t address_v;       // +0x1c
    uint32_t address_w;       // +0x20
    float min_lod;            // +0x24
    float max_lod;            // +0x28
    uint32_t pad_2c;          // +0x2c
    float mip_lod_bias;       // +0x30
    // D3D12's order, anisotropy before comparison. 0x1412b96b0 writes +0x34 from the game's byte +8 & 0x1f (the
    // anisotropy: the game's sampler ladder at 0x145783d2c sets 1, 2, 4, 8, 16 there), and +0x40 from its byte +9 when
    // its flags' bit 7 (the comparison reduction) is set, else 1 (NEVER).
    uint32_t max_anisotropy;  // +0x34
    uint32_t pad_38[2];       // +0x38..+0x3f
    uint32_t comparison_func; // +0x40
    float border_color[4];    // +0x44..+0x53
    uint32_t tail[6];         // +0x54..+0x6b
};
static_assert(sizeof(D3D12XboxSamplerDesc) == 0x6c);
static_assert(offsetof(D3D12XboxSamplerDesc, max_anisotropy) == 0x34);
static_assert(offsetof(D3D12XboxSamplerDesc, comparison_func) == 0x40);

// ---------------------------------------------------------------- the 32-byte host descriptor (q18, q21)
// RTV and DSV descriptors (slots 20, 21) are the layer's own: the 32-byte host descriptor below. Shader-visible
// descriptors (slots 17-19, 61, 70, 71) are the console's own words (desc/hw_descriptors.h, d3d12_xs.cpp writers).
// Every descriptor the device writes is 32 self-contained, position-independent bytes,
// valid wherever the game copies them (slot 24 or its own copies). The device's byte +0x18 is set so the game
// routes CBVs and copies through the device (q21).
//   buffer kinds (CBV, SRV/UAV of a buffer, raw-address views): `payload` is the final device address the GPU
//     memory component resolved at creation (an unresolvable address stops loudly there), `bytes` the range.
//   texture views and samplers: `payload` is (generation << 32 | index) in the device's view or sampler table: one
//     specific VkImageView (format, mips, layers, aspect) or VkSampler. A destroyed view's slot changes generation,
//     so a stale descriptor stops loudly instead of naming another view.
// `kind` carries a tag in its high bits so that bytes the device never wrote are recognised.
// This is the layer's half of the shader binding contract; the shader side's half is written separately.
enum class DescriptorKind : uint32_t {
    Null = 0,
    Cbv = 1,
    SrvBuffer = 2,
    SrvTexture = 3,
    UavBuffer = 4,
    UavTexture = 5,
    Rtv = 6,
    Dsv = 7,
    Sampler = 8,
    AccelerationStructure = 9,
};
inline constexpr uint32_t kDescriptorTag = 0xD5C00000u;

struct alignas(8) HostDescriptor {
    uint64_t payload;  // +0x00 final device address, or packed view/sampler handle
    uint32_t bytes;    // +0x08 buffer kinds: bytes in the view
    uint32_t format;   // +0x0c DXGI format of the view (0 for raw / structured buffers)
    uint32_t stride;   // +0x10 buffer kinds: structure stride; texture kinds: the D3D12 view dimension
    uint32_t flags;    // +0x14 buffer kinds: D3D12 buffer view flags (1 = raw); DSV: D3D12_DSV_FLAGS
    uint32_t reserved; // +0x18
    uint32_t kind;     // +0x1c kDescriptorTag | DescriptorKind (0: a null descriptor)

    DescriptorKind descriptor_kind() const noexcept {
        return (kind & 0xFFF00000u) == kDescriptorTag ? static_cast<DescriptorKind>(kind & 0xFFu)
                                                      : DescriptorKind::Null;
    }
};
static_assert(sizeof(HostDescriptor) == 32);

inline constexpr uint32_t kDescriptorStrideBytes = 32;
// A sampler descriptor is the console's S#, four dwords: the game's shaders index a sampler heap (s[16:17]) at 16 bytes
// a sampler (`s_lshl_b32 ..., 4`, and literal offsets such as 0x430), so a sampler heap's stride is 16, not the 32 of
// resource and view descriptors (picture2, `local/native/picture2/sampler_stride_finding.md`).
inline constexpr uint32_t kSamplerDescriptorStrideBytes = 16;
inline constexpr uint32_t descriptor_stride_bytes(uint32_t heap_type) noexcept {
    return heap_type == 1 ? kSamplerDescriptorStrideBytes : kDescriptorStrideBytes;
}

// ---------------------------------------------------------------- Console DXGI formats used in Slice 1 & Q24
inline constexpr uint32_t kDxgiFormatUnknown = 0;
inline constexpr uint32_t kDxgiFormatR32G32B32A32Float = 2;
inline constexpr uint32_t kDxgiFormatR16G16B16A16Float = 10;
inline constexpr uint32_t kDxgiFormatR10G10B10A2Unorm = 24;
inline constexpr uint32_t kDxgiFormatR8G8B8A8Typeless = 27;
inline constexpr uint32_t kDxgiFormatR8G8B8A8Unorm = 28;     // 0x1c (display SDR default)
inline constexpr uint32_t kDxgiFormatR8G8B8A8UnormSrgb = 29; // 0x1d
inline constexpr uint32_t kDxgiFormatD32Float = 40;          // 0x28
inline constexpr uint32_t kDxgiFormatR32Uint = 42;           // 0x2a
inline constexpr uint32_t kDxgiFormatD24UnormS8Uint = 45;    // 0x2d
inline constexpr uint32_t kDxgiFormatR16Uint = 57;           // 0x39
inline constexpr uint32_t kDxgiFormatB8G8R8A8Unorm = 87;     // 0x57 (lut_identity)
inline constexpr uint32_t kDxgiFormatB8G8R8A8UnormSrgb = 91; // 0x5b
inline constexpr uint32_t kDxgiFormatBc1Unorm = 71;
inline constexpr uint32_t kDxgiFormatBc3Unorm = 77;
inline constexpr uint32_t kDxgiFormatBc4Unorm = 80;
inline constexpr uint32_t kDxgiFormatBc5Unorm = 83;
inline constexpr uint32_t kDxgiFormatBc6hUf16 = 95;
inline constexpr uint32_t kDxgiFormatBc7Unorm = 98; // Q24 worked texture

} // namespace host::gfx
