#pragma once

// Shared decoder for Xbox Scarlett FSSM XBSC_UsedResourceInfo tables inside DXBC containers
// (DXBC -> DXIL -> XDAT -> XBCH(zlib) -> FSSM). Used by both RT-pool checking and compute
// dispatch packet capture to identify the exact descriptor-table slots a shader reads/writes.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace host::gfx {

struct FssmUsedResource {
    uint8_t resource_type = 0;        // XBSC_D3DSemanticType: 0=SRV, 1=SAMPLER, 2=CBV, 3=UAV
    uint8_t root_type = 0;            // 0=IMMEDIATE_SAMPLER, 1=ROOT_DESC_64, 2=ROOT_DESC_32, 3=DESCRIPTOR_TABLE_RANGE
    uint8_t reg_count = 0;            // 4=V# buffer, 8=T# image
    uint8_t orig_slot = 0;            // RootLayout::parameters index
    uint32_t table_offset_dwords = 0; // byte offset from table start = table_offset_dwords * 4
    bool dynamically_indexed = false;
    bool local_rootsig = false;
};

// Exact static descriptor-table slots referenced by a shader's FSSM XBSC_UsedResourceInfo table.
// When `known` is true and `!table_dynamic(p)`, `slots` is the complete sorted list of resource-heap
// descriptor slots (SRVs, CBVs, and UAVs) that table `p` accesses.
struct ShaderUsedTableSlots {
    struct Slot {
        uint8_t param = 0;
        uint8_t resource_type = 0; // 0=SRV, 2=CBV, 3=UAV
        uint32_t slot = 0;         // 32-byte descriptor index (byte_offset / 32)
        bool operator==(const Slot&) const = default;
    };

    bool known = false;
    uint64_t dynamic_table_mask = 0; // bit p set when table p uses dynamic indexing or non-32B-aligned offsets
    std::vector<Slot> slots;         // sorted and deduplicated by (param, slot)

    bool table_dynamic(uint32_t param) const noexcept {
        return param >= 64u || ((dynamic_table_mask >> param) & 1ull) != 0ull;
    }
};

// Decodes raw XBSC_UsedResourceInfo entries from a DXBC container's FSSM payload.
// Returns true for a valid FSSM payload (even if it references zero resources), false otherwise.
bool decode_fssm_used_resources(const void* data, size_t size, uint32_t payload_index,
                                std::vector<FssmUsedResource>& out);

// Decodes static descriptor-table slots (SRVs, CBVs, UAVs) and per-table dynamic-indexing flags
// from a DXBC container's FSSM payload. Sets `out.known = true` on success.
bool decode_shader_used_table_slots(const void* data, size_t size, uint32_t payload_index, ShaderUsedTableSlots& out);

// Summary of directly-indexed (`ResourceDescriptorHeap`, kind == 2) loads decoded from FSSM XBSC_Passthrough
// CombinedDescriptorLoadInfo (type 7). SamplerDescriptorHeap loads (rcls == 3, rkind == 14) do not access mutable
// buffers or images and are excluded. Fails closed (`known == false`, all access flags true) on invalid/truncated
// blobs.
struct FssmDirectHeapAccess {
    bool known = false;
    bool uav_any = false;     // any kind == 2 with rcls == 1 (UAV) or unknown rcls > 3
    bool uav_image = false;   // any kind == 2 with rcls == 1 (UAV) and non-buffer/sampler rkind
    bool read_buffer = false; // any kind == 2 with rcls in {0, 2} (SRV/CBV) and buffer/cbv/tbuffer/rtas/unknown rkind
    bool read_image = false;  // any kind == 2 with rcls in {0, 2} (SRV/CBV) and texture/unknown rkind
};

// Decodes FSSM XBSC_Passthrough CombinedDescriptorLoadInfo (type 7) into `out`. Returns true for a valid FSSM payload
// whose passthrough list terminates cleanly (an absent type 7 node means zero dynamic loads, setting `out.known = true`
// and all access flags false); returns false on invalid/truncated blobs (fail-closed).
bool decode_fssm_direct_heap_access(const void* data, size_t size, uint32_t payload_index, FssmDirectHeapAccess& out);

// Decodes FSSM XBSC_Passthrough CombinedDescriptorLoadInfo (type 7) to check whether the shader performs any
// directly-indexed (`ResourceDescriptorHeap`, kind == 2) UAV texture load (rcls == 1, non-buffer/sampler kind).
// Returns true for a valid FSSM payload whose passthrough list terminates cleanly (an absent type 7 node means
// zero dynamic descriptor loads, setting `out_has_direct_uav_img = false`); returns false on invalid/truncated blobs.
bool decode_fssm_direct_uav_image_access(const void* data, size_t size, uint32_t payload_index,
                                         bool& out_has_direct_uav_img);

// Conservative straight-line RDNA2 (GFX10) pixel-shader analyzer: returns a bitmask of MRT indices [0..7]
// whose exported alpha channel is statically proven to be constant 1.0f on every execution path (no branches,
// EXEC modifications, kills, or untracked VGPR writes). False negatives are safe; false positives are disallowed.
uint8_t analyze_rdna2_ps_const_one_alpha_mrt_mask(const uint32_t* code, size_t words) noexcept;

// Inflates the FSSM payload from a DXBC container and runs `analyze_rdna2_ps_const_one_alpha_mrt_mask` on its
// RDNA2 ISA code section. Returns 0 if the container is invalid or cannot be proven straight-line.
uint8_t decode_ps_const_one_alpha_mrt_mask(const void* data, size_t size, uint32_t payload_index = 0);

// Conservative RDNA2 (GFX10.3) ISA scan: returns true iff every instruction in `code[0..words)` decodes cleanly,
// setting `out_uses_images = false` only when zero MIMG (image) instructions appear anywhere in the shader.
// Returns false (setting `out_uses_images = true`) on empty, truncated, or unrecognized encodings.
bool analyze_rdna2_uses_images(const uint32_t* code, size_t words, bool& out_uses_images) noexcept;

// Inflates the FSSM payload from a DXBC container and runs `analyze_rdna2_uses_images` on its RDNA2 ISA code section.
// Returns true on clean decode (false with `out_uses_images = true` for non-FSSM or invalid containers).
bool decode_cs_uses_images(const void* data, size_t size, uint32_t payload_index, bool& out_uses_images);

} // namespace host::gfx
