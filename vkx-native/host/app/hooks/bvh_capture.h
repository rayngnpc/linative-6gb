#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gfx/bvh_capture_format.h"

namespace host::gfx::memory {
class GpuMemory;
}

namespace host::app {

// Exact Win64 / Xbox Series ABI layouts shared between bvh_announce.cpp and bvh_capture.cpp.
struct D3D12RaytracingGeometryTrianglesDesc {
    uint64_t transform3x4;
    uint32_t index_format; // DXGI_FORMAT: 57 = R16_UINT, 42 = R32_UINT, 0 = UNKNOWN
    uint32_t vertex_format;
    uint32_t index_count;
    uint32_t vertex_count;
    uint64_t index_buffer;
    uint64_t vertex_start;
    uint64_t vertex_stride;
};
static_assert(sizeof(D3D12RaytracingGeometryTrianglesDesc) == 48);

struct D3D12RaytracingGeometryAabbsDesc {
    uint64_t aabb_count;
    uint64_t aabb_start;
    uint64_t aabb_stride;
};
static_assert(sizeof(D3D12RaytracingGeometryAabbsDesc) == 24);

struct D3D12RaytracingGeometryDesc {
    uint32_t type; // 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS
    uint32_t flags;
    union {
        D3D12RaytracingGeometryTrianglesDesc triangles;
        D3D12RaytracingGeometryAabbsDesc aabbs;
    };
};
static_assert(sizeof(D3D12RaytracingGeometryDesc) == 56);

struct D3D12BuildRaytracingInputs {
    uint32_t type;  // 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL
    uint32_t flags; // bit 5 (0x20) = PERFORM_UPDATE
    uint32_t num_descs;
    uint32_t descs_layout; // 0 = ELEMENTS_ARRAY, 1 = ARRAY_OF_POINTERS
    uint64_t descs_ptr;    // InstanceDescs (GPU VA) or pGeometryDescs / ppGeometryDescs (CPU ptr)
};
static_assert(sizeof(D3D12BuildRaytracingInputs) == 24);

struct D3D12BuildRaytracingDesc {
    uint64_t dest;
    D3D12BuildRaytracingInputs inputs;
    uint64_t source;
    uint64_t scratch;
};
static_assert(sizeof(D3D12BuildRaytracingDesc) == 48);

struct D3D12RaytracingPostbuildInfoDesc {
    uint64_t dest_buffer;
    uint32_t info_type;
    uint32_t pad;
};
static_assert(sizeof(D3D12RaytracingPostbuildInfoDesc) == 16);

struct D3D12XboxXdxrStreamDesc {
    uint64_t size_in_bytes;
    const void* stream;
};
static_assert(sizeof(D3D12XboxXdxrStreamDesc) == 16);

struct D3D12XboxBuildRaytracingBatchedDesc2 {
    D3D12BuildRaytracingDesc desc;
    uint32_t num_postbuild_info_descs;
    uint32_t pad;
    const D3D12RaytracingPostbuildInfoDesc* postbuild_info_descs;
    D3D12XboxXdxrStreamDesc stream_desc;
};
static_assert(sizeof(D3D12XboxBuildRaytracingBatchedDesc2) == 80);

struct D3D12RaytracingPrebuildInfo {
    uint64_t result_data_max_size_bytes;
    uint64_t scratch_data_size_bytes;
    uint64_t update_scratch_data_size_bytes;
};
static_assert(sizeof(D3D12RaytracingPrebuildInfo) == 24);

// Memory reader callback injected by the caller (live host uses GpuMemory + xmem; unit tests use
// synthetic buffers without needing Vulkan).
struct BvhGuestRead {
    host::gfx::bvh_cap::PayloadStatus status = host::gfx::bvh_cap::PayloadStatus::None;
    host::gfx::bvh_cap::ReadSource source = host::gfx::bvh_cap::ReadSource::None;
    uint64_t region_id = 0;
    uint32_t bound_frame = 0;
    uint8_t row = 0;
    uint8_t arena_alias = 0;
    uint8_t resource_heap = 0;
};

struct BvhMemAccess {
    std::function<BvhGuestRead(uint64_t va)> probe_va;
    std::function<BvhGuestRead(uint64_t va, uint64_t bytes, std::vector<uint8_t>& out, bool cpu_ptr_hint)> read_bytes;
};

BvhMemAccess make_live_bvh_mem_access(host::gfx::memory::GpuMemory& gm);

struct BvhCaptureOptions {
    std::string path;
    uint64_t max_payload_bytes = 512ull << 20; // bvh_capture_max_mb (default 512 MiB)
    double window_start_s = 0.0;               // bvh_capture_window_s "start,end" (0,0 = whole run)
    double window_end_s = 0.0;
};

class BvhCaptureWriter {
  public:
    BvhCaptureWriter() = default;
    ~BvhCaptureWriter();
    BvhCaptureWriter(const BvhCaptureWriter&) = delete;
    BvhCaptureWriter& operator=(const BvhCaptureWriter&) = delete;

    bool open(const BvhCaptureOptions& opts);
    void close();
    bool is_open() const { return file_ != nullptr; }

    void record_build(const BvhMemAccess& mem, uint32_t entry_kind, void* cmd_list, uint32_t batch_index,
                      uint32_t batch_count, const D3D12BuildRaytracingDesc& desc,
                      const D3D12XboxXdxrStreamDesc* stream_desc, uint32_t num_postbuild,
                      const D3D12RaytracingPostbuildInfoDesc* postbuild, const D3D12RaytracingPrebuildInfo& prebuild,
                      uint64_t declared_dest_bytes, uint64_t caller_pc);

    void record_rehydrate(const BvhMemAccess& mem, void* cmd_list, uint32_t batch_index, uint32_t batch_count,
                          const D3D12BuildRaytracingDesc& desc, uint64_t hdr_cpu_va, uint64_t hdr_bytes,
                          uint64_t dest_bytes, int32_t return_hr, uint64_t caller_pc);

    void record_copy(const BvhMemAccess& mem, void* cmd_list, uint64_t dest_va, uint64_t src_va, uint32_t mode,
                     uint64_t known_bytes, uint64_t caller_pc);

    struct Stats {
        uint64_t builds = 0;
        uint64_t rehydrates = 0;
        uint64_t copies = 0;
        uint64_t blobs_written = 0;
        uint64_t blobs_deduped = 0;
        uint64_t payload_bytes_written = 0;
    };
    Stats stats() const;

  private:
    struct BlobKey {
        uint64_t size = 0;
        uint64_t hash = 0;
        bool operator==(const BlobKey& o) const { return size == o.size && hash == o.hash; }
    };
    struct BlobKeyHash {
        size_t operator()(const BlobKey& k) const { return size_t(k.hash ^ (k.size * 0x9e3779b97f4a7c15ull)); }
    };

    uint64_t now_ns() const;
    bool in_dense_window(uint64_t t_ns) const;
    uint64_t bump_gen(uint64_t va);
    uint64_t lookup_gen(uint64_t va) const;
    uint64_t emit_blob(const BvhMemAccess& mem, uint64_t va, uint64_t bytes, bool allow_payload, bool cpu_ptr_hint,
                       BvhGuestRead& out_info, std::vector<uint8_t>* keep_bytes = nullptr);
    void capture_geometries(const BvhMemAccess& mem, const D3D12BuildRaytracingInputs& inputs, bool allow_payload,
                            std::vector<host::gfx::bvh_cap::GeometryRecord>& out);
    void write_record(host::gfx::bvh_cap::RecordKind kind, const void* data, uint32_t bytes, const void* tail = nullptr,
                      uint32_t tail_bytes = 0);

    mutable std::mutex mu_;
    FILE* file_ = nullptr;
    BvhCaptureOptions opts_;
    uint64_t start_ns_ = 0;
    uint64_t next_seq_ = 1;
    uint64_t next_blob_id_ = 1;
    std::unordered_map<uint64_t, uint64_t> va_gen_;
    std::unordered_map<BlobKey, uint64_t, BlobKeyHash> blob_dedup_;
    Stats stats_{};
};

// "start,end" seconds into the capture's window; false (unchanged) when it does not read.
bool parse_bvh_capture_window(const char* s, double& start_s, double& end_s);
// The process-wide capture's settings (the launch configuration's bvh_capture*), before the first build; an empty path
// leaves it off.
void configure_bvh_capture(const BvhCaptureOptions& opts);
// Returns the process-wide capture writer when one is configured, or nullptr when disabled.
BvhCaptureWriter* active_bvh_capture();

} // namespace host::app
