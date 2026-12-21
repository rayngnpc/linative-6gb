#include "bvh_capture.h"
#include "diag/diag.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gfx/memory/gpu_memory.h"
#include "gfx/rt_manager.h"
#include "mem/xmem.h"

namespace host::app {

namespace {

using namespace host::gfx::bvh_cap;

uint64_t monotonic_now_ns() {
    using clock = std::chrono::steady_clock;
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count());
}

uint64_t fnv1a_64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t vertex_format_bytes(uint32_t dxgi_format) {
    // Common DXGI_FORMAT values for raytracing triangle vertex positions:
    // 2  = R32G32B32A32_FLOAT (16), 6 = R32G32B32_FLOAT (12), 16 = R32G32_FLOAT (8),
    // 10 = R16G16B16A16_FLOAT (8), 11 = R16G16B16A16_UNORM (8), 13 = R16G16B16A16_SNORM (8),
    // 34 = R16G16_FLOAT (4), 35 = R16G16_UNORM (4), 37 = R16G16_SNORM (4).
    switch (dxgi_format) {
    case 2:
        return 16;
    case 6:
        return 12;
    case 10:
    case 11:
    case 13:
    case 16:
        return 8;
    case 34:
    case 35:
    case 37:
        return 4;
    default:
        return 16;
    }
}

uint64_t index_format_bytes(uint32_t dxgi_format) {
    if (dxgi_format == 57u) // DXGI_FORMAT_R16_UINT
        return 2;
    if (dxgi_format == 42u) // DXGI_FORMAT_R32_UINT
        return 4;
    return 0;
}

bool pages_mapped_in_reserved(uint64_t va, uint64_t bytes) {
    const uint64_t start = va & ~(host::mem::kPageSize - 1ull);
    const uint64_t end = (va + bytes + host::mem::kPageSize - 1ull) & ~(host::mem::kPageSize - 1ull);
    for (uint64_t p = start; p < end; p += host::mem::kPageSize) {
        if (host::mem::frame_at(p) == 0)
            return false;
    }
    return true;
}

BvhCaptureOptions g_capture_options; // configure_bvh_capture

} // namespace

bool parse_bvh_capture_window(const char* s, double& start_s, double& end_s) {
    if (!s || !s[0])
        return false;
    char* comma = nullptr;
    const double a = std::strtod(s, &comma);
    if (!comma || *comma != ',')
        return false;
    char* end = nullptr;
    const double b = std::strtod(comma + 1, &end);
    if (end == comma + 1 || b < a)
        return false;
    start_s = a;
    end_s = b;
    return true;
}

void configure_bvh_capture(const BvhCaptureOptions& opts) {
    g_capture_options = opts;
}

BvhMemAccess make_live_bvh_mem_access(host::gfx::memory::GpuMemory& gm) {
    BvhMemAccess acc;
    acc.probe_va = [&gm](uint64_t va) -> BvhGuestRead {
        BvhGuestRead r;
        if (!va)
            return r;
        const auto cls = gm.classification_of(va);
        r.row = uint8_t(cls.row);
        r.arena_alias = cls.arena_alias ? 1u : 0u;
        r.resource_heap = cls.resource_heap ? 1u : 0u;
        r.bound_frame = gm.bound_frame(va);
        host::mem::with_region(va, [&](const host::mem::Region& reg) { r.region_id = reg.id; });
        return r;
    };
    acc.read_bytes = [&gm](uint64_t va, uint64_t bytes, std::vector<uint8_t>& out, bool cpu_ptr_hint) -> BvhGuestRead {
        BvhGuestRead info;
        if (!va || !bytes) {
            info.status = PayloadStatus::None;
            return info;
        }
        const auto cls = gm.classification_of(va);
        info.row = uint8_t(cls.row);
        info.arena_alias = cls.arena_alias ? 1u : 0u;
        info.resource_heap = cls.resource_heap ? 1u : 0u;
        info.bound_frame = gm.bound_frame(va);

        bool in_region = false;
        bool cpu_readable = false;
        host::mem::Backing backing = host::mem::Backing::Placeholder;
        uint64_t reg_end = 0;
        host::mem::with_region(va, [&](const host::mem::Region& reg) {
            info.region_id = reg.id;
            if (va >= reg.base && va < reg.base + reg.size) {
                in_region = true;
                reg_end = reg.base + reg.size;
                backing = reg.backing;
                cpu_readable = reg.vis.cpu != host::mem::CpuAccess::None;
            }
        });

        // Streaming arena GPU alias: read through GpuMemory's frame-file mirror rather than dereferencing VA.
        // Never call the fatal read_alias_bytes path — an unbound alias page must record Unmapped and continue.
        if (cls.arena_alias && !cpu_ptr_hint) {
            if (!in_region || bytes > reg_end - va) {
                info.status = PayloadStatus::Unmapped;
                return info;
            }
            out.assign(size_t(bytes), 0);
            if (!gm.try_read_alias_bytes(va, bytes, out.data())) {
                out.clear();
                info.status = PayloadStatus::Unmapped;
                return info;
            }
            info.status = PayloadStatus::Captured;
            info.source = ReadSource::ArenaAlias;
            return info;
        }

        if (cls.row == host::gfx::memory::Row::VideoOnly && !cpu_ptr_hint) {
            info.status = PayloadStatus::GpuOnly;
            return info;
        }

        if (!in_region) {
            // Rehydrate CPU header pointers may live in guest heap/executable mappings outside xmem windows.
            if (cpu_ptr_hint) {
                out.resize(size_t(bytes));
                std::memcpy(out.data(), reinterpret_cast<const void*>(va), size_t(bytes));
                info.status = PayloadStatus::Captured;
                info.source = ReadSource::HeaderCpu;
                return info;
            }
            info.status = PayloadStatus::Unmapped;
            return info;
        }

        if (bytes > reg_end - va || backing == host::mem::Backing::Placeholder) {
            info.status = PayloadStatus::Unmapped;
            return info;
        }
        if (!cpu_readable) {
            info.status = PayloadStatus::GpuOnly;
            return info;
        }
        if (backing == host::mem::Backing::Reserved && !pages_mapped_in_reserved(va, bytes)) {
            info.status = PayloadStatus::Unmapped;
            return info;
        }
        out.resize(size_t(bytes));
        std::memcpy(out.data(), reinterpret_cast<const void*>(va), size_t(bytes));
        info.status = PayloadStatus::Captured;
        info.source = cpu_ptr_hint ? ReadSource::HeaderCpu : ReadSource::DirectCpu;
        return info;
    };
    return acc;
}

BvhCaptureWriter::~BvhCaptureWriter() {
    close();
}

bool BvhCaptureWriter::open(const BvhCaptureOptions& opts) {
    std::lock_guard lk(mu_);
    if (file_) {
        std::fclose(file_);
        file_ = nullptr;
    }
    opts_ = opts;
    if (opts_.path.empty())
        return false;
    file_ = std::fopen(opts_.path.c_str(), "wb");
    if (!file_) {
        char q[256];
        DIAG(gpu_bvh_capture_failed, "path=%s", diag::quote(q, sizeof q, opts_.path.c_str()));
        return false;
    }
    start_ns_ = monotonic_now_ns();
    next_seq_ = 1;
    next_blob_id_ = 1;
    va_gen_.clear();
    blob_dedup_.clear();
    stats_ = {};
    FileHeader hdr{};
    hdr.start_monotonic_ns = start_ns_;
    std::fwrite(&hdr, sizeof(hdr), 1, file_);
    std::fflush(file_);
    char q[256];
    DIAG_ALWAYS(gpu_bvh_capture, "phase=open path=%s max_mib=%llu window_start_s=%.1f window_end_s=%.1f",
                diag::quote(q, sizeof q, opts_.path.c_str()),
                static_cast<unsigned long long>(opts_.max_payload_bytes >> 20), opts_.window_start_s,
                opts_.window_end_s);
    return true;
}

void BvhCaptureWriter::close() {
    std::lock_guard lk(mu_);
    if (!file_)
        return;
    std::fflush(file_);
    std::fclose(file_);
    file_ = nullptr;
    DIAG_ALWAYS(gpu_bvh_capture,
                "phase=close builds=%llu rehydrates=%llu copies=%llu blobs=%llu dedup=%llu payload_mib=%.2f",
                static_cast<unsigned long long>(stats_.builds), static_cast<unsigned long long>(stats_.rehydrates),
                static_cast<unsigned long long>(stats_.copies), static_cast<unsigned long long>(stats_.blobs_written),
                static_cast<unsigned long long>(stats_.blobs_deduped),
                double(stats_.payload_bytes_written) / (1024.0 * 1024.0));
}

BvhCaptureWriter::Stats BvhCaptureWriter::stats() const {
    std::lock_guard lk(mu_);
    return stats_;
}

uint64_t BvhCaptureWriter::now_ns() const {
    const uint64_t t = monotonic_now_ns();
    return t >= start_ns_ ? (t - start_ns_) : 0;
}

bool BvhCaptureWriter::in_dense_window(uint64_t t_ns) const {
    if (opts_.window_end_s <= 0.0)
        return true;
    const double s = double(t_ns) * 1e-9;
    return s >= opts_.window_start_s && s <= opts_.window_end_s;
}

uint64_t BvhCaptureWriter::bump_gen(uint64_t va) {
    if (!va)
        return 0;
    return ++va_gen_[va];
}

uint64_t BvhCaptureWriter::lookup_gen(uint64_t va) const {
    if (!va)
        return 0;
    const auto it = va_gen_.find(va);
    return it != va_gen_.end() ? it->second : 0;
}

void BvhCaptureWriter::write_record(RecordKind kind, const void* data, uint32_t bytes, const void* tail,
                                    uint32_t tail_bytes) {
    if (!file_)
        return;
    RecordHeader rh{};
    rh.kind = uint16_t(kind);
    rh.payload_bytes = bytes + tail_bytes;
    rh.seq = next_seq_++;
    std::fwrite(&rh, sizeof(rh), 1, file_);
    if (bytes && data)
        std::fwrite(data, 1, bytes, file_);
    if (tail_bytes && tail)
        std::fwrite(tail, 1, tail_bytes, file_);
    std::fflush(file_);
}

uint64_t BvhCaptureWriter::emit_blob(const BvhMemAccess& mem, uint64_t va, uint64_t bytes, bool allow_payload,
                                     bool cpu_ptr_hint, BvhGuestRead& out_info, std::vector<uint8_t>* keep_bytes) {
    out_info = {};
    if (!va || !bytes) {
        out_info.status = PayloadStatus::None;
        return 0;
    }
    if (!allow_payload) {
        out_info = mem.probe_va(va);
        out_info.status = PayloadStatus::WindowSkipped;
        return 0;
    }
    std::vector<uint8_t> raw;
    out_info = mem.read_bytes(va, bytes, raw, cpu_ptr_hint);
    if (out_info.status != PayloadStatus::Captured || raw.size() != bytes)
        return 0;
    if (keep_bytes)
        *keep_bytes = raw;

    const uint64_t hash = fnv1a_64(raw.data(), raw.size());
    const BlobKey key{bytes, hash};
    if (const auto it = blob_dedup_.find(key); it != blob_dedup_.end()) {
        ++stats_.blobs_deduped;
        return it->second;
    }
    if (opts_.max_payload_bytes && stats_.payload_bytes_written + bytes > opts_.max_payload_bytes) {
        out_info.status = PayloadStatus::BudgetCapped;
        return 0;
    }
    const uint64_t bid = next_blob_id_++;
    BlobRecord br{};
    br.blob_id = bid;
    br.guest_va = va;
    br.byte_size = bytes;
    br.content_hash = hash;
    br.region_id = out_info.region_id;
    br.bound_frame = out_info.bound_frame;
    br.mem_row = out_info.row;
    br.read_source = uint8_t(out_info.source);
    write_record(RecordKind::Blob, &br, sizeof(br), raw.data(), uint32_t(raw.size()));
    blob_dedup_.emplace(key, bid);
    ++stats_.blobs_written;
    stats_.payload_bytes_written += bytes;
    return bid;
}

void BvhCaptureWriter::capture_geometries(const BvhMemAccess& mem, const D3D12BuildRaytracingInputs& inputs,
                                          bool allow_payload, std::vector<GeometryRecord>& out) {
    out.clear();
    if (!inputs.num_descs || !inputs.descs_ptr)
        return;
    const auto* arr = reinterpret_cast<const D3D12RaytracingGeometryDesc*>(inputs.descs_ptr);
    const auto* ptrs = reinterpret_cast<const D3D12RaytracingGeometryDesc* const*>(inputs.descs_ptr);
    out.reserve(inputs.num_descs);
    for (uint32_t i = 0; i < inputs.num_descs; ++i) {
        const D3D12RaytracingGeometryDesc* g = (inputs.descs_layout == 1u) ? ptrs[i] : &arr[i];
        GeometryRecord gr{};
        if (!g) {
            out.push_back(gr);
            continue;
        }
        gr.type = g->type;
        gr.flags = g->flags;
        if (g->type == 0u) {
            const auto& t = g->triangles;
            gr.transform3x4_va = t.transform3x4;
            gr.index_format = t.index_format;
            gr.vertex_format = t.vertex_format;
            gr.index_count = t.index_count;
            gr.vertex_count = t.vertex_count;
            gr.index_buffer_va = t.index_buffer;
            gr.vertex_start_va = t.vertex_start;
            gr.vertex_stride = t.vertex_stride;

            if (t.transform3x4) {
                BvhGuestRead xi{};
                gr.xform_blob_id = emit_blob(mem, t.transform3x4, 48ull, allow_payload, false, xi);
                gr.xform_status = uint8_t(xi.status);
                gr.xform_row = xi.row;
            }
            if (t.index_buffer && t.index_count) {
                if (t.index_format == 53u) {
                    // RAGE meshlet index buffer (DXGI_FORMAT_R16_TYPELESS = 53): exact byte extent comes from its
                    // 12-byte header (12 + 16*clusters + 4*triangles + align_up(2*vertex_refs, 4)), matching
                    // RtManager::probe_rage_meshlet_ib. Respect strict window enforcement (0 reads outside window).
                    if (!allow_payload) {
                        const BvhGuestRead pi = mem.probe_va(t.index_buffer);
                        gr.ib_status = uint8_t(PayloadStatus::WindowSkipped);
                        gr.ib_row = pi.row;
                        gr.ib_region_id = pi.region_id;
                        gr.ib_bound_frame = pi.bound_frame;
                    } else {
                        std::vector<uint8_t> hdr_raw;
                        const BvhGuestRead hi = mem.read_bytes(t.index_buffer, 12ull, hdr_raw, false);
                        gr.ib_row = hi.row;
                        gr.ib_region_id = hi.region_id;
                        gr.ib_bound_frame = hi.bound_frame;
                        if (hi.status != PayloadStatus::Captured || hdr_raw.size() != 12u) {
                            gr.ib_status =
                                uint8_t(hi.status == PayloadStatus::Captured ? PayloadStatus::ReadFailed : hi.status);
                        } else {
                            uint32_t hdr[3] = {};
                            std::memcpy(hdr, hdr_raw.data(), sizeof(hdr));
                            const uint32_t clusters = hdr[0] & 0x1ffffu;
                            const uint32_t triangles = hdr[1];
                            const uint32_t vertex_refs = hdr[2];
                            const uint32_t requested_prims = t.index_count / 3u;
                            if (clusters == 0 || triangles == 0 || vertex_refs == 0 || requested_prims > triangles) {
                                gr.ib_status = uint8_t(PayloadStatus::ReadFailed);
                            } else {
                                const uint64_t payload_bytes = 12ull + uint64_t(clusters) * 16ull +
                                                               uint64_t(triangles) * 4ull +
                                                               uint64_t(vertex_refs) * 2ull;
                                gr.ib_bytes = (payload_bytes + 3ull) & ~3ull;
                                BvhGuestRead ii{};
                                gr.ib_blob_id = emit_blob(mem, t.index_buffer, gr.ib_bytes, allow_payload, false, ii);
                                gr.ib_status = uint8_t(ii.status);
                                gr.ib_row = ii.row;
                                gr.ib_region_id = ii.region_id;
                                gr.ib_bound_frame = ii.bound_frame;
                            }
                        }
                    }
                } else if (const uint64_t idx_elem = index_format_bytes(t.index_format); idx_elem != 0) {
                    gr.ib_bytes = uint64_t(t.index_count) * idx_elem;
                    BvhGuestRead ii{};
                    gr.ib_blob_id = emit_blob(mem, t.index_buffer, gr.ib_bytes, allow_payload, false, ii);
                    gr.ib_status = uint8_t(ii.status);
                    gr.ib_row = ii.row;
                    gr.ib_region_id = ii.region_id;
                    gr.ib_bound_frame = ii.bound_frame;
                }
            }
            if (t.vertex_start && t.vertex_count) {
                if (t.vertex_format == 16u) {
                    // RAGE 24-24-16 quantized vertices: 32-byte origin/axis_rot/scale header at vertex_start - 32
                    // followed by vertex_count * 8 quantized vertex bytes (matching RtManager). gr.vertex_start_va
                    // stays the descriptor's vertex_start; BlobRecord::guest_va records vertex_start - 32.
                    if (t.vertex_start < 32ull) {
                        gr.vb_status = uint8_t(PayloadStatus::ReadFailed);
                    } else {
                        const uint64_t qvb_va = t.vertex_start - 32ull;
                        gr.vb_bytes = 32ull + uint64_t(t.vertex_count) * 8ull;
                        BvhGuestRead vi{};
                        gr.vb_blob_id = emit_blob(mem, qvb_va, gr.vb_bytes, allow_payload, false, vi);
                        gr.vb_status = uint8_t(vi.status);
                        gr.vb_row = vi.row;
                        gr.vb_region_id = vi.region_id;
                        gr.vb_bound_frame = vi.bound_frame;
                    }
                } else {
                    const uint64_t elem = vertex_format_bytes(t.vertex_format);
                    const uint64_t raw_stride = t.vertex_stride & 0x7fffu;
                    const uint64_t stride = raw_stride ? raw_stride : elem;
                    gr.vb_bytes = (uint64_t(t.vertex_count) - 1ull) * stride + std::max<uint64_t>(stride, elem);
                    BvhGuestRead vi{};
                    gr.vb_blob_id = emit_blob(mem, t.vertex_start, gr.vb_bytes, allow_payload, false, vi);
                    gr.vb_status = uint8_t(vi.status);
                    gr.vb_row = vi.row;
                    gr.vb_region_id = vi.region_id;
                    gr.vb_bound_frame = vi.bound_frame;
                }
            }
        } else if (g->type == 1u) {
            const auto& a = g->aabbs;
            gr.aabb_count = a.aabb_count;
            gr.aabb_start_va = a.aabb_start;
            gr.aabb_stride = a.aabb_stride;
            if (a.aabb_start && a.aabb_count &&
                host::gfx::rt_aabb_array_bytes(a.aabb_count, a.aabb_stride, gr.aabb_bytes)) {
                BvhGuestRead ai{};
                gr.aabb_blob_id = emit_blob(mem, a.aabb_start, gr.aabb_bytes, allow_payload, false, ai);
                gr.aabb_status = uint8_t(ai.status);
                gr.aabb_row = ai.row;
            }
        }
        out.push_back(gr);
    }
}

void BvhCaptureWriter::record_build(const BvhMemAccess& mem, uint32_t entry_kind, void* cmd_list, uint32_t batch_index,
                                    uint32_t batch_count, const D3D12BuildRaytracingDesc& desc,
                                    const D3D12XboxXdxrStreamDesc* stream_desc, uint32_t num_postbuild,
                                    const D3D12RaytracingPostbuildInfoDesc* postbuild,
                                    const D3D12RaytracingPrebuildInfo& prebuild, uint64_t declared_dest_bytes,
                                    uint64_t caller_pc) {
    std::lock_guard lk(mu_);
    if (!file_)
        return;
    const uint64_t t_ns = now_ns();
    const bool allow_payload = in_dense_window(t_ns);
    const bool is_update = (desc.inputs.flags & 0x20u) != 0u;
    const bool is_blas = desc.inputs.type == 1u;

    const uint64_t src_gen = lookup_gen(desc.source);
    const uint64_t dst_gen = bump_gen(desc.dest);
    const BvhGuestRead dst_probe = mem.probe_va(desc.dest);

    BuildRecord br{};
    br.timestamp_ns = t_ns;
    br.caller_pc = caller_pc;
    br.cmd_list_id = reinterpret_cast<uint64_t>(cmd_list);
    br.batch_index = batch_index;
    br.batch_count = batch_count;
    br.entry_kind = entry_kind;
    br.inputs_type = desc.inputs.type;
    br.inputs_flags = desc.inputs.flags;
    br.num_descs = desc.inputs.num_descs;
    br.descs_layout = desc.inputs.descs_layout;
    br.num_postbuild = postbuild ? num_postbuild : 0u;
    br.inputs_descs_ptr = desc.inputs.descs_ptr;
    br.dest_va = desc.dest;
    br.dest_gen = dst_gen;
    br.source_va = desc.source;
    br.source_gen = src_gen;
    br.scratch_va = desc.scratch;
    br.dest_region_id = dst_probe.region_id;
    br.dest_bound_frame = dst_probe.bound_frame;
    br.dest_row = dst_probe.row;
    br.dest_arena_alias = dst_probe.arena_alias;
    br.dest_resource_heap = dst_probe.resource_heap;
    br.is_update = is_update ? 1u : 0u;
    br.prebuild_result_bytes = prebuild.result_data_max_size_bytes;
    br.prebuild_scratch_bytes = prebuild.scratch_data_size_bytes;
    br.prebuild_update_scratch_bytes = prebuild.update_scratch_data_size_bytes;
    br.declared_dest_bytes = declared_dest_bytes;
    br.stream_size_bytes = stream_desc ? stream_desc->size_in_bytes : 0ull;

    std::vector<uint8_t> tail;
    if (br.num_postbuild) {
        const size_t off = tail.size();
        tail.resize(off + br.num_postbuild * sizeof(PostbuildDesc));
        for (uint32_t j = 0; j < br.num_postbuild; ++j) {
            PostbuildDesc pd{};
            pd.dest_buffer = postbuild[j].dest_buffer;
            pd.info_type = postbuild[j].info_type;
            std::memcpy(tail.data() + off + j * sizeof(pd), &pd, sizeof(pd));
        }
    }

    if (is_blas) {
        std::vector<GeometryRecord> geoms;
        capture_geometries(mem, desc.inputs, allow_payload, geoms);
        br.num_geometries_recorded = uint32_t(geoms.size());
        if (!geoms.empty()) {
            const size_t off = tail.size();
            const size_t nbytes = geoms.size() * sizeof(GeometryRecord);
            tail.resize(off + nbytes);
            std::memcpy(tail.data() + off, geoms.data(), nbytes);
        }
    } else if (desc.inputs.type == 0u) {
        TlasPayload tp{};
        std::vector<BlasRef> refs;
        if (desc.inputs.num_descs && desc.inputs.descs_ptr) {
            const uint64_t bytes = (desc.inputs.descs_layout == 1u) ? uint64_t(desc.inputs.num_descs) * 8ull
                                                                    : uint64_t(desc.inputs.num_descs) * 64ull;
            tp.instances_bytes = bytes;
            BvhGuestRead ii{};
            std::vector<uint8_t> inst_raw;
            tp.instances_blob_id = emit_blob(mem, desc.inputs.descs_ptr, bytes, allow_payload, false, ii, &inst_raw);
            tp.instances_status = uint8_t(ii.status);
            tp.instances_row = ii.row;
            tp.instances_region_id = ii.region_id;
            tp.instances_bound_frame = ii.bound_frame;

            if (desc.inputs.descs_layout == 0u && inst_raw.size() == bytes) {
                refs.reserve(desc.inputs.num_descs);
                for (uint32_t i = 0; i < desc.inputs.num_descs; ++i) {
                    uint32_t w[16];
                    std::memcpy(w, inst_raw.data() + size_t(i) * 64u, 64);
                    const uint64_t blas_va = uint64_t(w[14]) | (uint64_t(w[15]) << 32);
                    if (!blas_va)
                        continue;
                    BlasRef ref{};
                    ref.instance_index = i;
                    ref.instance_id_mask = w[12];
                    ref.instance_flags = w[13];
                    ref.blas_va = blas_va;
                    ref.blas_gen = lookup_gen(blas_va);
                    refs.push_back(ref);
                }
            }
        }
        tp.num_blas_refs = uint32_t(refs.size());
        const size_t off = tail.size();
        tail.resize(off + sizeof(tp) + refs.size() * sizeof(BlasRef));
        std::memcpy(tail.data() + off, &tp, sizeof(tp));
        if (!refs.empty())
            std::memcpy(tail.data() + off + sizeof(tp), refs.data(), refs.size() * sizeof(BlasRef));
    }

    write_record(RecordKind::Build, &br, sizeof(br), tail.data(), uint32_t(tail.size()));
    ++stats_.builds;
}

void BvhCaptureWriter::record_rehydrate(const BvhMemAccess& mem, void* cmd_list, uint32_t batch_index,
                                        uint32_t batch_count, const D3D12BuildRaytracingDesc& desc, uint64_t hdr_cpu_va,
                                        uint64_t hdr_bytes, uint64_t dest_bytes, int32_t return_hr,
                                        uint64_t caller_pc) {
    std::lock_guard lk(mu_);
    if (!file_)
        return;
    const uint64_t t_ns = now_ns();
    const bool allow_payload = in_dense_window(t_ns);

    const uint64_t src_gen = lookup_gen(desc.source);
    const uint64_t dst_gen = bump_gen(desc.dest);
    const BvhGuestRead dst_probe = mem.probe_va(desc.dest);

    RehydrateRecord rr{};
    rr.timestamp_ns = t_ns;
    rr.caller_pc = caller_pc;
    rr.cmd_list_id = reinterpret_cast<uint64_t>(cmd_list);
    rr.batch_index = batch_index;
    rr.batch_count = batch_count;
    rr.return_hr = return_hr;
    rr.inputs_flags = desc.inputs.flags;
    rr.num_descs = desc.inputs.num_descs;
    rr.descs_layout = desc.inputs.descs_layout;
    rr.inputs_descs_ptr = desc.inputs.descs_ptr;
    rr.dest_va = desc.dest;
    rr.dest_gen = dst_gen;
    rr.source_va = desc.source;
    rr.source_gen = src_gen;
    rr.hdr_cpu_va = hdr_cpu_va;
    rr.scratch_va = desc.scratch;
    rr.hdr_bytes = hdr_bytes;
    rr.dest_bytes = dest_bytes;
    rr.dest_region_id = dst_probe.region_id;
    rr.dest_bound_frame = dst_probe.bound_frame;
    rr.dest_row = dst_probe.row;
    rr.dest_arena_alias = dst_probe.arena_alias;
    rr.dest_resource_heap = dst_probe.resource_heap;

    const uint64_t packed_src = hdr_cpu_va ? hdr_cpu_va : desc.source;
    const uint64_t packed_sz = hdr_bytes ? hdr_bytes : dest_bytes;
    if (packed_src && packed_sz) {
        BvhGuestRead pi{};
        std::vector<uint8_t> packed_raw;
        rr.packed_blob_id = emit_blob(mem, packed_src, packed_sz, allow_payload, hdr_cpu_va != 0, pi, &packed_raw);
        rr.packed_status = uint8_t(pi.status);
        if (packed_raw.size() >= sizeof(rr.header_words))
            std::memcpy(rr.header_words, packed_raw.data(), sizeof(rr.header_words));
    }

    std::vector<GeometryRecord> geoms;
    capture_geometries(mem, desc.inputs, allow_payload, geoms);
    rr.num_geometries_recorded = uint32_t(geoms.size());
    write_record(RecordKind::Rehydrate, &rr, sizeof(rr), geoms.data(), uint32_t(geoms.size() * sizeof(GeometryRecord)));
    ++stats_.rehydrates;
}

void BvhCaptureWriter::record_copy(const BvhMemAccess& mem, void* cmd_list, uint64_t dest_va, uint64_t src_va,
                                   uint32_t mode, uint64_t known_bytes, uint64_t caller_pc) {
    std::lock_guard lk(mu_);
    if (!file_)
        return;
    const uint64_t src_gen = lookup_gen(src_va);
    const uint64_t dst_gen = bump_gen(dest_va);
    const BvhGuestRead dp = mem.probe_va(dest_va);
    const BvhGuestRead sp = mem.probe_va(src_va);

    CopyRecord cr{};
    cr.timestamp_ns = now_ns();
    cr.caller_pc = caller_pc;
    cr.cmd_list_id = reinterpret_cast<uint64_t>(cmd_list);
    cr.dest_va = dest_va;
    cr.dest_gen = dst_gen;
    cr.src_va = src_va;
    cr.src_gen = src_gen;
    cr.known_bytes = known_bytes;
    cr.dest_region_id = dp.region_id;
    cr.src_region_id = sp.region_id;
    cr.mode = mode;
    cr.dest_bound_frame = dp.bound_frame;
    cr.src_bound_frame = sp.bound_frame;
    cr.dest_row = dp.row;
    cr.src_row = sp.row;
    write_record(RecordKind::Copy, &cr, sizeof(cr));
    ++stats_.copies;
}

BvhCaptureWriter* active_bvh_capture() {
    static BvhCaptureWriter* const instance = []() -> BvhCaptureWriter* {
        if (g_capture_options.path.empty())
            return nullptr;
        auto* w = new BvhCaptureWriter();
        if (!w->open(g_capture_options)) {
            delete w;
            return nullptr;
        }
        std::atexit([] {
            if (BvhCaptureWriter* c = active_bvh_capture())
                c->close();
        });
        return w;
    }();
    return instance;
}

} // namespace host::app
