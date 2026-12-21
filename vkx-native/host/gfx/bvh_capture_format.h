#pragma once

// Binary capture stream format for XboxBvhBuilder.dll inputs, packed rehydration payloads,
// TLAS 64-byte instance arrays, copy/compact events, and per-VA address generations.
//
// Shared by the host capture hook (native/host/app/src/bvh_capture.cpp), unit tests, and
// offline native-AS replay/benchmark tools. Append-only length-prefixed records so a capture
// truncated by timeout or _exit stays valid up to the last completed record.

#include <cstdint>

namespace host::gfx::bvh_cap {

inline constexpr uint32_t kMagic = 0x50435642u; // 'BVCP'
inline constexpr uint32_t kVersion = 1u;

enum class RecordKind : uint16_t {
    Blob = 1,
    Build = 2,
    Rehydrate = 3,
    Copy = 4,
};

enum class PayloadStatus : uint8_t {
    None = 0,          // field not present (null VA or zero count)
    Captured = 1,      // full bytes stored under blob_id (possibly deduplicated)
    WindowSkipped = 2, // outside configured time window (metadata still recorded)
    BudgetCapped = 3,  // VKX_BVH_CAPTURE_MAX_MB reached (metadata still recorded)
    GpuOnly = 4,       // VideoOnly or CPU-inaccessible region
    Unmapped = 5,      // VA outside any mapped region or sparse reserved page absent
    ReadFailed = 6,    // bounds/read error
};

enum class ReadSource : uint8_t {
    None = 0,
    DirectCpu = 1,
    ArenaAlias = 2,
    HeaderCpu = 3,
};

struct FileHeader {
    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    uint32_t header_bytes = sizeof(FileHeader);
    uint32_t flags = 0;
    uint64_t start_monotonic_ns = 0;
    uint64_t reserved = 0;
};
static_assert(sizeof(FileHeader) == 32);

struct RecordHeader {
    uint16_t kind = 0; // RecordKind
    uint16_t flags = 0;
    uint32_t payload_bytes = 0; // bytes immediately following this header
    uint64_t seq = 0;           // monotonic record sequence number
};
static_assert(sizeof(RecordHeader) == 16);

// Followed by `byte_size` raw bytes.
struct BlobRecord {
    uint64_t blob_id = 0;
    uint64_t guest_va = 0;
    uint64_t byte_size = 0;
    uint64_t content_hash = 0; // FNV-1a 64 over the raw payload
    uint64_t region_id = 0;
    uint32_t bound_frame = 0;
    uint8_t mem_row = 0;
    uint8_t read_source = 0; // ReadSource
    uint16_t pad = 0;
};
static_assert(sizeof(BlobRecord) == 48);

struct PostbuildDesc {
    uint64_t dest_buffer = 0;
    uint32_t info_type = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(PostbuildDesc) == 16);

// Typed geometry entry matching D3D12_RAYTRACING_GEOMETRY_DESC plus captured payload handles.
struct GeometryRecord {
    uint32_t type = 0;  // 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS
    uint32_t flags = 0; // D3D12_RAYTRACING_GEOMETRY_FLAGS
    // Triangles fields (valid when type == 0):
    uint64_t transform3x4_va = 0;
    uint32_t index_format = 0; // DXGI_FORMAT: 57 = R16_UINT, 42 = R32_UINT, 0 = UNKNOWN
    uint32_t vertex_format = 0;
    uint32_t index_count = 0;
    uint32_t vertex_count = 0;
    uint64_t index_buffer_va = 0;
    uint64_t vertex_start_va = 0;
    uint64_t vertex_stride = 0;
    // AABBs fields (valid when type == 1):
    uint64_t aabb_count = 0;
    uint64_t aabb_start_va = 0;
    uint64_t aabb_stride = 0;
    // Captured blobs (0 when not captured):
    uint64_t vb_blob_id = 0;
    uint64_t ib_blob_id = 0;
    uint64_t xform_blob_id = 0;
    uint64_t aabb_blob_id = 0;
    uint64_t vb_bytes = 0;
    uint64_t ib_bytes = 0;
    uint64_t aabb_bytes = 0;
    uint64_t vb_region_id = 0;
    uint64_t ib_region_id = 0;
    uint32_t vb_bound_frame = 0;
    uint32_t ib_bound_frame = 0;
    uint8_t vb_status = 0;    // PayloadStatus
    uint8_t ib_status = 0;    // PayloadStatus
    uint8_t xform_status = 0; // PayloadStatus
    uint8_t aabb_status = 0;  // PayloadStatus
    uint8_t vb_row = 0;
    uint8_t ib_row = 0;
    uint8_t xform_row = 0;
    uint8_t aabb_row = 0;
};
static_assert(sizeof(GeometryRecord) == 168);

struct BlasRef {
    uint32_t instance_index = 0;
    uint32_t instance_id_mask = 0; // word 12 of D3D12_RAYTRACING_INSTANCE_DESC
    uint32_t instance_flags = 0;   // word 13 of D3D12_RAYTRACING_INSTANCE_DESC
    uint32_t pad = 0;
    uint64_t blas_va = 0;
    uint64_t blas_gen = 0; // generation of blas_va observed at TLAS build time (0 if unseen)
};
static_assert(sizeof(BlasRef) == 32);

// Followed by `num_blas_refs` BlasRef entries.
struct TlasPayload {
    uint64_t instances_blob_id = 0;
    uint64_t instances_bytes = 0;
    uint64_t instances_region_id = 0;
    uint32_t instances_bound_frame = 0;
    uint32_t num_blas_refs = 0;
    uint8_t instances_status = 0; // PayloadStatus
    uint8_t instances_row = 0;
    uint16_t pad = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(TlasPayload) == 40);

// Build record payload layout:
//   BuildRecord
//   PostbuildDesc[num_postbuild]
//   if inputs_type == 1 (BLAS): GeometryRecord[num_geometries_recorded]
//   if inputs_type == 0 (TLAS): TlasPayload + BlasRef[num_blas_refs]
struct BuildRecord {
    uint64_t timestamp_ns = 0;
    uint64_t caller_pc = 0;
    uint64_t cmd_list_id = 0;
    uint32_t batch_index = 0;
    uint32_t batch_count = 0;
    uint32_t entry_kind = 0;  // 0 = Single, 1 = Batched2X
    uint32_t inputs_type = 0; // 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL
    uint32_t inputs_flags = 0;
    uint32_t num_descs = 0;
    uint32_t descs_layout = 0; // 0 = ELEMENTS_ARRAY, 1 = ARRAY_OF_POINTERS
    uint32_t num_postbuild = 0;
    uint32_t num_geometries_recorded = 0;
    uint32_t dest_bound_frame = 0;
    uint64_t inputs_descs_ptr = 0;
    uint64_t dest_va = 0;
    uint64_t dest_gen = 0;
    uint64_t source_va = 0;
    uint64_t source_gen = 0;
    uint64_t scratch_va = 0;
    uint64_t dest_region_id = 0;
    uint64_t prebuild_result_bytes = 0;
    uint64_t prebuild_scratch_bytes = 0;
    uint64_t prebuild_update_scratch_bytes = 0;
    uint64_t declared_dest_bytes = 0;
    uint64_t stream_size_bytes = 0;
    uint8_t dest_row = 0;
    uint8_t dest_arena_alias = 0;
    uint8_t dest_resource_heap = 0;
    uint8_t is_update = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(BuildRecord) == 168);

// Rehydrate record payload layout:
//   RehydrateRecord
//   GeometryRecord[num_geometries_recorded]
struct RehydrateRecord {
    uint64_t timestamp_ns = 0;
    uint64_t caller_pc = 0;
    uint64_t cmd_list_id = 0;
    uint32_t batch_index = 0;
    uint32_t batch_count = 0;
    int32_t return_hr = 0;
    uint32_t inputs_flags = 0;
    uint32_t num_descs = 0;
    uint32_t descs_layout = 0;
    uint32_t num_geometries_recorded = 0;
    uint32_t dest_bound_frame = 0;
    uint64_t inputs_descs_ptr = 0;
    uint64_t dest_va = 0;
    uint64_t dest_gen = 0;
    uint64_t source_va = 0;
    uint64_t source_gen = 0;
    uint64_t hdr_cpu_va = 0;
    uint64_t scratch_va = 0;
    uint64_t hdr_bytes = 0;
    uint64_t dest_bytes = 0;
    uint64_t dest_region_id = 0;
    uint64_t packed_blob_id = 0;
    uint32_t header_words[16] = {};
    uint8_t packed_status = 0; // PayloadStatus
    uint8_t dest_row = 0;
    uint8_t dest_arena_alias = 0;
    uint8_t dest_resource_heap = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(RehydrateRecord) == 216);

struct CopyRecord {
    uint64_t timestamp_ns = 0;
    uint64_t caller_pc = 0;
    uint64_t cmd_list_id = 0;
    uint64_t dest_va = 0;
    uint64_t dest_gen = 0;
    uint64_t src_va = 0;
    uint64_t src_gen = 0;
    uint64_t known_bytes = 0;
    uint64_t dest_region_id = 0;
    uint64_t src_region_id = 0;
    uint32_t mode = 0;
    uint32_t dest_bound_frame = 0;
    uint32_t src_bound_frame = 0;
    uint8_t dest_row = 0;
    uint8_t src_row = 0;
    uint16_t pad = 0;
};
static_assert(sizeof(CopyRecord) == 96);

} // namespace host::gfx::bvh_cap
