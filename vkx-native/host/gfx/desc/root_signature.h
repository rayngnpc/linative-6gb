#pragma once

// Pure root-signature decoders, console cache key, and the two d3d12_xs.dll root-signature exports
// imported by the game and shipped package DLLs (Q37, Q38):
//
// - Q38 PRIV packed root-signature decoder: exact C++ port of native/areas/graphics/root_signature.py,
//   verified bit-for-bit against local/native/q38/vectors.json (333 corpus parts + 64 fuzz vectors,
//   including all 24 end-check failures).
// - DXBC RTS0 decoder: verified against real RTS0 containers inside local/game/XboxBvhBuilder.dll
//   (all 52 compute shader containers) and local/game/amd_fidelityfx_upscaler_xbox.dll.
// - D3D12SerializeVersionedRootSignature: builds an ID3DBlob carrying standard DXBC RTS0 (+ console
//   PRIV dc e2 for empty local signatures such as 0x14247fc40 with flags 0x80), preserving high flag bits
//   such as XboxBvhBuilder's 0x03000000 and matching XboxBvhBuilder (slot 4 -> slot 3 -> Device::16 -> slot 2)
//   and the game's serializer path (0x1455ac80a).
// - D3D12CreateRootSignatureDeserializer: returns ID3D12RootSignatureDeserializer (v1.0, 20-byte
//   D3D12DescriptorRange entries matching amd_fidelityfx_upscaler_xbox.dll+0x4fa7) or
//   ID3D12VersionedRootSignatureDeserializer (v1.0 & v1.1).
//
// Pure data & COM ABI layer: no Vulkan runtime objects, no device dependency.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gfx/gfx_abi.h"

namespace host {
class ImportRegistry;
}

namespace host::gfx {

struct RootDescriptorRangeLayout {
    uint32_t range_type = 0; // 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER
    uint32_t num_descriptors = 0;
    uint32_t base_shader_register = 0;
    uint32_t register_space = 0;
    uint32_t flags = 0;
    uint32_t offset_in_descriptors_from_table_start = 0xFFFFFFFFu;
};

struct RootParameterLayout {
    uint32_t parameter_type = 0; // 0=TABLE, 1=32BIT_CONSTANTS, 2=CBV, 3=SRV, 4=UAV
    uint32_t shader_visibility = 0;
    uint32_t declared_ranges = 0;                  // NumDescriptorRanges from PRIV header (or ranges.size())
    std::vector<RootDescriptorRangeLayout> ranges; // valid when parameter_type == 0
    D3D12RootConstants constants{};                // valid when parameter_type == 1
    D3D12RootDescriptor1 descriptor{};             // valid when parameter_type == 2, 3, or 4
};

// Typed root-signature layout consumed by PipelineDesc and the graphics core.
struct RootLayout {
    uint32_t version = 2; // 1 = v1.0, 2 = v1.1
    uint32_t flags = 0;
    uint16_t layout_id = 0; // Q38 id: tables | (const_dwords << 3) | (root_srvs << 8)
    bool has_console_cache_key = false;
    uint32_t console_cache_key = 0; // flags | (layout_id << 16), matching 0x140fa0a7e

    std::vector<RootParameterLayout> parameters;
    // Static samplers are stored as decoded data; no runtime object depends on them yet
    // (Q38 shows 54 sampler sets share one cache key; Q41 is verifying inline shader samplers).
    std::vector<D3D12StaticSamplerDesc> static_samplers;

    // Exact Q38 PRIV decoder diagnostics
    size_t priv_consumed = 0;
    bool priv_end_check_ok = true;
    bool from_priv = false;
};

// The unordered-access slots of a signature's descriptor tables: a table's slots are its ranges' descriptors in
// list order, 32 bytes each (areas/graphics/q38, "A table slot's kind"). `known` is false until a signature was
// read; `overflow` when it has more unordered-access runs than fit (none in the game's 6,282 signatures does).
struct TableUavSlots {
    struct Run {
        uint8_t parameter = 0; // the root parameter index of the table
        uint16_t first = 0, count = 0;
    };
    static constexpr uint32_t kMaxRuns = 6;
    Run run[kMaxRuns]{};
    uint8_t runs = 0;
    bool known = false;
    bool overflow = false;
};
TableUavSlots table_uav_slots(const RootLayout& layout);
// The slots a descriptor table parameter declares: the end of its furthest range, its ranges laid out as
// table_uav_slots lays them. UINT32_MAX when a range is unbounded or the parameter is not a table. A reader of the
// game's table stops there: what follows a small table is often inline constants, not descriptors.
uint32_t table_slots(const RootParameterLayout& param) noexcept;

// Computes the Q38 16-bit layout summary id: tables | (const_dwords << 3) | (root_srvs << 8).
uint16_t compute_console_layout_id(const RootLayout& layout) noexcept;

// Decodes a Q38 console PRIV packed payload (bytes AFTER the `dc e2` prefix).
// Exact port of native/areas/graphics/root_signature.py::decode().
// Returns out.priv_end_check_ok (true iff len - 3 <= consumed <= len).
bool decode_priv_packed_root_signature(const uint8_t* packed, size_t len, RootLayout& out);

// Decodes a full Q38 PRIV part (must begin with 0xdc, 0xe2).
bool decode_priv_part_root_signature(const uint8_t* priv_data, size_t priv_len, RootLayout& out);

// Serializes a D3D12VersionedRootSignatureDesc (v1.0 or v1.1) into a standard DXBC container with an RTS0 chunk
// (plus an accompanying PRIV dc e2 chunk for empty local signatures such as 0x14247fc40 with flags 0x80).
bool serialize_versioned_root_signature_dxbc(const D3D12VersionedRootSignatureDesc& desc,
                                             std::vector<uint8_t>& out_dxbc);

// Serializes a decoded layout (the game's PRIV part decoded) the way gfxRootSignature_UnpackSerialize
// (0x1455ac630) does: a v1.1 description of its parameters, ranges and static samplers, through the serializer
// above. What device slot 16 receives for one of the game's own programs.
bool serialize_root_layout_dxbc(const RootLayout& layout, std::vector<uint8_t>& out_dxbc);

// Decodes a DXBC container (RTS0 or PRIV dc e2), raw PRIV part (dc e2...), or raw RTS0 payload into RootLayout.
bool decode_root_signature_blob(const void* data, size_t size, RootLayout& out);

// Creates a COM ID3D12RootSignatureDeserializer or ID3D12VersionedRootSignatureDeserializer object.
int32_t create_root_signature_deserializer(const void* src_data, uint64_t src_size, const Guid* riid,
                                           void** pp_deserializer);

// Registers d3d12_xs.dll!D3D12SerializeVersionedRootSignature and
// d3d12_xs.dll!D3D12CreateRootSignatureDeserializer in an ImportRegistry.
void register_desc_imports(ImportRegistry& registry);

extern "C" {
GFX_MS_ABI int32_t host_D3D12SerializeVersionedRootSignature(const D3D12VersionedRootSignatureDesc* desc,
                                                             void** pp_blob, void** pp_error_blob);
GFX_MS_ABI int32_t host_D3D12CreateRootSignatureDeserializer(const void* src_data, uint64_t src_size, const Guid* riid,
                                                             void** pp_deserializer);
}

} // namespace host::gfx
