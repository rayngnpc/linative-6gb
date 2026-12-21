#include "gfx/rt_manager.h"
#include "gfx/rt_manager_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"

namespace host::gfx {

using namespace rt_detail;

namespace {

VkFormat dxgi_to_vk_vertex_format(uint32_t dxgi, uint32_t& elem_bytes) {
    switch (dxgi) {
    case 6: // DXGI_FORMAT_R32G32B32_FLOAT
        elem_bytes = 12;
        return VK_FORMAT_R32G32B32_SFLOAT;
    case 2: // DXGI_FORMAT_R32G32B32A32_FLOAT
        elem_bytes = 16;
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 10: // DXGI_FORMAT_R16G16B16A16_FLOAT
        elem_bytes = 8;
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 11: // DXGI_FORMAT_R16G16B16A16_UNORM
        elem_bytes = 8;
        return VK_FORMAT_R16G16B16A16_UNORM;
    case 13: // DXGI_FORMAT_R16G16B16A16_SNORM
        elem_bytes = 8;
        return VK_FORMAT_R16G16B16A16_SNORM;
    case 16: // DXGI_FORMAT_R32G32_FLOAT (note: RAGE quantized vfmt=16 is handled explicitly before this helper)
        elem_bytes = 8;
        return VK_FORMAT_R32G32_SFLOAT;
    case 34: // DXGI_FORMAT_R16G16_FLOAT
        elem_bytes = 4;
        return VK_FORMAT_R16G16_SFLOAT;
    case 35: // DXGI_FORMAT_R16G16_UNORM
        elem_bytes = 4;
        return VK_FORMAT_R16G16_UNORM;
    case 37: // DXGI_FORMAT_R16G16_SNORM
        elem_bytes = 4;
        return VK_FORMAT_R16G16_SNORM;
    default:
        elem_bytes = 0;
        return VK_FORMAT_UNDEFINED;
    }
}

bool dxgi_to_vk_index_type(uint32_t dxgi, VkIndexType& out_type, uint32_t& elem_bytes) {
    if (dxgi == 0u) {
        out_type = VK_INDEX_TYPE_NONE_KHR;
        elem_bytes = 0;
        return true;
    }
    if (dxgi == 57u) { // DXGI_FORMAT_R16_UINT
        out_type = VK_INDEX_TYPE_UINT16;
        elem_bytes = 2;
        return true;
    }
    if (dxgi == 42u) { // DXGI_FORMAT_R32_UINT
        out_type = VK_INDEX_TYPE_UINT32;
        elem_bytes = 4;
        return true;
    }
    out_type = VK_INDEX_TYPE_NONE_KHR;
    elem_bytes = 0;
    return false;
}

// The Vulkan triangle geometry the native BLAS build gives one guest triangle descriptor (device addresses aside),
// shared by the build (record_blas_batch_locked) and its guest-facing sizing (prebuild_sizes):
//   - no vertices: an empty non-indexed R32G32B32_SFLOAT geometry (the index format is not examined);
//   - RAGE 24-24-16 quantized vertices (DXGI 16, 8-byte stride; both unpack shaders assume it): unpacked to
//     R32G32B32_SFLOAT at stride 12;
//   - RAGE meshlet indices (53): unpacked to UINT32, no index buffer below 3 indices;
//   - otherwise the DXGI vertex format at the guest stride (bit 15 is XboxBvhBuilder's winding flip, 26711.dis +03d0,
//     +04f4) and R16/R32 or no indices.
struct BlasTriangleShape {
    VkFormat vertex_format = VK_FORMAT_UNDEFINED;
    VkDeviceSize vertex_stride = 0;
    uint32_t vertex_elem_bytes = 0; // guest bytes per vertex (DXGI formats)
    VkIndexType index_type = VK_INDEX_TYPE_NONE_KHR;
    uint32_t index_elem_bytes = 0; // guest bytes per index (R16/R32)
    uint32_t primitive_count = 0;
    bool empty = false;
    bool quantized = false;
    bool meshlet = false;
};

// nullptr, or why the native build cannot take the descriptor (`error` set to the matching RtOpError).
const char* blas_triangle_shape(const RtTriangleGeomDesc& t, BlasTriangleShape& s, RtOpError& error) noexcept {
    s = {};
    const uint64_t raw_stride = t.vertex_stride & 0x7fffu;
    if (t.vertex_format == 16u) {
        if (t.vertex_count != 0u && raw_stride != 0u && raw_stride != 8u) {
            error = RtOpError::UnsupportedVertexFormat;
            return "unsupported RAGE quantized vertex stride (expected 8)";
        }
        s.quantized = true;
        s.vertex_format = VK_FORMAT_R32G32B32_SFLOAT;
        s.vertex_stride = 12;
    } else {
        s.vertex_format = dxgi_to_vk_vertex_format(t.vertex_format, s.vertex_elem_bytes);
        if (s.vertex_format == VK_FORMAT_UNDEFINED) {
            error = RtOpError::UnsupportedVertexFormat;
            return "unsupported BLAS vertex format";
        }
        s.vertex_stride = raw_stride ? raw_stride : s.vertex_elem_bytes;
    }
    if (t.vertex_count == 0u) {
        s = {};
        s.empty = true;
        s.vertex_format = VK_FORMAT_R32G32B32_SFLOAT;
        s.vertex_stride = 12;
        return nullptr;
    }
    if (t.index_format == 53u) {
        s.meshlet = true;
        s.primitive_count = t.index_count / 3u;
        s.index_type = s.primitive_count ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR;
        return nullptr;
    }
    if (!dxgi_to_vk_index_type(t.index_format, s.index_type, s.index_elem_bytes)) {
        error = RtOpError::UnsupportedIndexFormat;
        return "unsupported BLAS index format";
    }
    s.primitive_count = (s.index_type != VK_INDEX_TYPE_NONE_KHR ? t.index_count : t.vertex_count) / 3u;
    return nullptr;
}

constexpr uint64_t kPrebuildAlign = 256; // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT

uint64_t prebuild_bytes(VkDeviceSize vk_bytes) noexcept {
    return align_up(std::max<VkDeviceSize>(vk_bytes, 1), kPrebuildAlign);
}

} // namespace

const char* RtManager::prebuild_sizes(uint32_t inputs_type, uint32_t inputs_flags, uint32_t num_instances,
                                      std::span<const RtGeomDesc> geom_descs, RtPrebuildSizes& out) const {
    out = {};
    if (!ready_ || !fn_get_build_sizes_)
        return "native_rt_unavailable";
    if (inputs_type > 1u)
        return "unsupported_inputs_type";

    VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<uint32_t> max_prims;
    if (inputs_type == 0u) {
        VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        vg.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        vg.geometry.instances.arrayOfPointers = VK_FALSE;
        geoms.push_back(vg);
        max_prims.push_back(num_instances);
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = tlas_vk_build_flags(inputs_flags);
    } else {
        geoms.reserve(std::max<size_t>(geom_descs.size(), 1));
        max_prims.reserve(std::max<size_t>(geom_descs.size(), 1));
        for (const RtGeomDesc& g : geom_descs) {
            VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            if (g.flags & 0x1u)
                vg.flags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
            if (g.flags & 0x2u)
                vg.flags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
            uint32_t prims = 0;
            if (g.type == 0u) {
                BlasTriangleShape s{};
                RtOpError error = RtOpError::None;
                if (blas_triangle_shape(g.tri, s, error))
                    return error == RtOpError::UnsupportedIndexFormat ? "unsupported_index_format"
                                                                      : "unsupported_vertex_format";
                vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                auto& tri = vg.geometry.triangles;
                tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tri.vertexFormat = s.vertex_format;
                tri.vertexStride = s.vertex_stride;
                if (!s.empty) {
                    tri.maxVertex = g.tri.vertex_count - 1u;
                    tri.indexType = g.tri.index_format != 0u ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR;
                    // The only address the size query examines: whether a transform is present (any non-null,
                    // 16-byte-aligned value; the build stages the guest's 48-byte transform).
                    if (g.tri.transform3x4_va)
                        tri.transformData.deviceAddress = 16;
                    prims = s.primitive_count;
                }
            } else if (g.type == 1u) {
                const uint64_t stride = g.aabb.aabb_stride ? g.aabb.aabb_stride : 24ull;
                if ((stride & 7ull) != 0 || stride > UINT32_MAX || g.aabb.aabb_count > UINT32_MAX)
                    return "aabb_layout_invalid";
                vg.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                vg.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
                vg.geometry.aabbs.stride = stride;
                prims = uint32_t(g.aabb.aabb_count);
            } else {
                return "unsupported_geom_type";
            }
            geoms.push_back(vg);
            max_prims.push_back(prims);
        }
        if (geoms.empty()) {
            // A BLAS with no geometry builds as one empty triangle geometry (record_blas_batch_locked).
            VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            vg.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            vg.geometry.triangles.vertexStride = 12;
            vg.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
            geoms.push_back(vg);
            max_prims.push_back(0);
        }
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bgi.flags = blas_vk_build_flags(inputs_flags, allow_position_fetch_, no_update_compaction_);
    }
    bgi.geometryCount = uint32_t(geoms.size());
    bgi.pGeometries = geoms.data();

    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    fn_get_build_sizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, max_prims.data(), &sizes);
    out.result_bytes = prebuild_bytes(sizes.accelerationStructureSize);
    out.scratch_bytes = prebuild_bytes(sizes.buildScratchSize);
    if ((bgi.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0)
        out.update_scratch_bytes = prebuild_bytes(sizes.updateScratchSize);
    return nullptr;
}

bool probe_rage_meshlet_ib(memory::GpuMemory& gm, uint64_t ib_va, uint32_t requested_prims, RageMeshletIbInfo& out,
                           std::string& why) {
    out = {};
    if (!ib_va) {
        why = "null RAGE meshlet IB address";
        return false;
    }
    const memory::Classification cls = gm.classification_of(ib_va);
    if (cls.row == memory::Row::NotGpu) {
        why = "RAGE meshlet IB at " + format_hex(ib_va) + " is not GPU-visible (Row::NotGpu)";
        return false;
    }
    const uint64_t rem = gm.bytes_to_range_end(ib_va);
    if (rem == UINT64_MAX || rem < 12ull) {
        why = "RAGE meshlet IB at " + format_hex(ib_va) + " truncated before 12-byte header (range_rem=" +
              (rem == UINT64_MAX ? std::string("unmapped") : std::to_string(rem)) + ")";
        return false;
    }

    uint32_t hdr[3] = {};
    if (cls.arena_alias) {
        if (!gm.try_read_alias_bytes(ib_va, sizeof(hdr), reinterpret_cast<uint8_t*>(hdr), &why)) {
            out.unbound_alias = true;
            why = "RAGE meshlet IB header at " + format_hex(ib_va) + " is unbound in streaming arena alias " + why;
            return false;
        }
    } else if (cls.row == memory::Row::VideoOnly) {
        why = "RAGE meshlet IB at " + format_hex(ib_va) + " is in VideoOnly memory (header unreadable on CPU)";
        return false;
    } else {
        bool readable = false;
        bool is_reserved = false;
        host::mem::with_region(ib_va, [&](const host::mem::Region& r) {
            if (ib_va >= r.base && ib_va + sizeof(hdr) <= r.base + r.size &&
                r.backing != host::mem::Backing::Placeholder && r.vis.cpu != host::mem::CpuAccess::None) {
                readable = true;
                is_reserved = (r.backing == host::mem::Backing::Reserved);
            }
        });
        if (readable && is_reserved) {
            const uint64_t p0 = ib_va & ~(host::mem::kPageSize - 1ull);
            const uint64_t p1 = (ib_va + sizeof(hdr) - 1ull) & ~(host::mem::kPageSize - 1ull);
            for (uint64_t p = p0; p <= p1; p += host::mem::kPageSize) {
                if (host::mem::frame_at(p) == 0) {
                    readable = false;
                    break;
                }
            }
        }
        if (!readable) {
            why = "RAGE meshlet IB header at " + format_hex(ib_va) + " is not CPU-readable";
            return false;
        }
        std::memcpy(hdr, reinterpret_cast<const void*>(ib_va), sizeof(hdr));
    }

    const uint32_t count_flags = hdr[0];
    const uint32_t clusters = count_flags & 0x1ffffu;
    const uint32_t triangles = hdr[1];
    const uint32_t vertex_refs = hdr[2];
    if (clusters == 0 || triangles == 0 || vertex_refs == 0) {
        out.zero_header = rage_meshlet_header_is_zero(count_flags, triangles, vertex_refs);
        out.implausible_header = !out.zero_header;
        why = "invalid RAGE meshlet IB header at " + format_hex(ib_va) + " (w0=" + format_hex(count_flags) +
              " clusters=" + std::to_string(clusters) + " triangles=" + std::to_string(triangles) +
              " vertex_refs=" + std::to_string(vertex_refs) + ")";
        return false;
    }
    if (requested_prims > triangles) {
        out.implausible_header = true;
        why = "RAGE meshlet IB at " + format_hex(ib_va) + " declares " + std::to_string(triangles) +
              " triangles, fewer than descriptor's " + std::to_string(requested_prims);
        return false;
    }

    const uint64_t payload_bytes =
        12ull + uint64_t(clusters) * 16ull + uint64_t(triangles) * 4ull + uint64_t(vertex_refs) * 2ull;
    const uint64_t exact_bytes = align_up(payload_bytes, 4ull);
    if (rem < exact_bytes) {
        out.implausible_header = true;
        why = "RAGE meshlet IB at " + format_hex(ib_va) + " truncated: format requires " + std::to_string(exact_bytes) +
              " bytes (payload=" + std::to_string(payload_bytes) + ", clusters=" + std::to_string(clusters) +
              ", triangles=" + std::to_string(triangles) + ", vertex_refs=" + std::to_string(vertex_refs) +
              "), but range has only " + std::to_string(rem) + " bytes";
        return false;
    }

    if (cls.arena_alias) {
        uint64_t missing_page = 0;
        if (!gm.check_alias_pages_bound(ib_va, exact_bytes, &missing_page)) {
            out.unbound_payload = true;
            why = "RAGE meshlet IB at " + format_hex(ib_va) + " truncated in streaming arena alias at page " +
                  format_hex(missing_page) + " (need " + std::to_string(exact_bytes) +
                  " bytes: clusters=" + std::to_string(clusters) + ", triangles=" + std::to_string(triangles) +
                  ", vertex_refs=" + std::to_string(vertex_refs) + ") " + gm.describe_alias_page(missing_page);
            return false;
        }
    }

    out.count_flags = count_flags;
    out.clusters = clusters;
    out.triangles = triangles;
    out.vertex_refs = vertex_refs;
    out.payload_bytes = payload_bytes;
    out.exact_bytes = exact_bytes;
    return true;
}

RtOpResult RtManager::record_blas_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                               memory::GpuMemory& gm, uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                               std::vector<std::function<void()>>& on_complete,
                                               std::vector<TouchedTransient>& touched, bool* out_in_place_as_update) {
    auto& batch = blas_scratch_batch_;
    auto& batch_geoms = blas_scratch_geoms_;
    auto& batch_ranges = blas_scratch_ranges_;
    auto& batch_guest_meta = blas_scratch_guest_meta_;
    auto& batch_unpacks = blas_scratch_unpacks_;
    auto& batch_unpack_dedup = blas_scratch_unpack_dedup_;
    auto& batch_dest_ranges = blas_scratch_dest_ranges_;
    auto& batch_src_vas = blas_scratch_src_vas_;
    auto& batch_displaced = blas_scratch_displaced_;
    batch.clear();
    batch_geoms.clear();
    batch_ranges.clear();
    batch_guest_meta.clear();
    batch_unpacks.clear();
    batch_unpack_dedup.clear();
    batch_dest_ranges.clear();
    batch_src_vas.clear();
    batch_displaced.clear();

    size_t total_geoms = 0;
    for (size_t oi = 0; oi < count; ++oi)
        total_geoms += std::max<size_t>(1u, ops[oi].build.geoms.size());
    batch.reserve(count);
    batch_geoms.reserve(total_geoms);
    batch_ranges.reserve(total_geoms);
    batch_guest_meta.reserve(total_geoms);

    auto blas_sig_matches = [&](const BlasBuildSignature& sig, VkBuildAccelerationStructureFlagsKHR build_flags,
                                const VkAccelerationStructureGeometryKHR* vk_geoms,
                                const VkAccelerationStructureBuildRangeInfoKHR* vk_ranges, size_t geom_count) noexcept {
        if (sig.build_flags != build_flags || sig.geoms.size() != geom_count)
            return false;
        for (size_t gi = 0; gi < geom_count; ++gi) {
            const VkAccelerationStructureGeometryKHR& vg = vk_geoms[gi];
            const BlasGeomSignature& gs = sig.geoms[gi];
            if (gs.geometry_type != vg.geometryType || gs.flags != vg.flags ||
                gs.max_primitive_count != vk_ranges[gi].primitiveCount)
                return false;
            if (vg.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                if (gs.vertex_format != vg.geometry.triangles.vertexFormat ||
                    gs.max_vertex != vg.geometry.triangles.maxVertex ||
                    gs.index_type != vg.geometry.triangles.indexType ||
                    gs.has_transform != (vg.geometry.triangles.transformData.deviceAddress != 0))
                    return false;
            } else if (gs.vertex_format != VK_FORMAT_UNDEFINED || gs.max_vertex != 0 ||
                       gs.index_type != VK_INDEX_TYPE_NONE_KHR || gs.has_transform) {
                return false;
            }
        }
        return true;
    };

    auto describe_blas_sig_mismatch = [](const BlasBuildSignature& sig,
                                         VkBuildAccelerationStructureFlagsKHR build_flags,
                                         const VkAccelerationStructureGeometryKHR* vk_geoms,
                                         const VkAccelerationStructureBuildRangeInfoKHR* vk_ranges,
                                         const BlasGeomGuestMeta* guest_meta, size_t geom_count) -> std::string {
        char buf[192];
        if (sig.build_flags != build_flags) {
            std::snprintf(buf, sizeof buf, "build_flags=0x%x->0x%x", unsigned(sig.build_flags), unsigned(build_flags));
            return buf;
        }
        if (sig.geoms.size() != geom_count) {
            std::snprintf(buf, sizeof buf, "geom_count=%zu->%zu", sig.geoms.size(), geom_count);
            return buf;
        }
        for (size_t gi = 0; gi < geom_count; ++gi) {
            const VkAccelerationStructureGeometryKHR& vg = vk_geoms[gi];
            const BlasGeomSignature& gs = sig.geoms[gi];
            const BlasGeomGuestMeta& gm_meta = guest_meta[gi];
            if (gs.geometry_type != vg.geometryType) {
                std::snprintf(buf, sizeof buf, "g%zu.type=%u->%u", gi, unsigned(gs.geometry_type),
                              unsigned(vg.geometryType));
                return buf;
            }
            if (gs.flags != vg.flags) {
                std::snprintf(buf, sizeof buf, "g%zu.flags=0x%x->0x%x", gi, unsigned(gs.flags), unsigned(vg.flags));
                return buf;
            }
            if (gs.max_primitive_count != vk_ranges[gi].primitiveCount) {
                std::snprintf(buf, sizeof buf, "g%zu.prims=%u->%u", gi, gs.max_primitive_count,
                              vk_ranges[gi].primitiveCount);
                return buf;
            }
            if (vg.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                if (gs.vertex_count != gm_meta.vertex_count || gs.max_vertex != vg.geometry.triangles.maxVertex) {
                    std::snprintf(buf, sizeof buf, "g%zu.verts=%u->%u", gi, gs.vertex_count, gm_meta.vertex_count);
                    return buf;
                }
                if (gs.vertex_format != vg.geometry.triangles.vertexFormat ||
                    gs.guest_vertex_format != gm_meta.guest_vertex_format) {
                    std::snprintf(buf, sizeof buf, "g%zu.vfmt=%u(dxgi:%u)->%u(dxgi:%u)", gi, unsigned(gs.vertex_format),
                                  gs.guest_vertex_format, unsigned(vg.geometry.triangles.vertexFormat),
                                  gm_meta.guest_vertex_format);
                    return buf;
                }
                if (gs.index_type != vg.geometry.triangles.indexType ||
                    gs.guest_index_format != gm_meta.guest_index_format) {
                    std::snprintf(buf, sizeof buf, "g%zu.itype=%u(dxgi:%u)->%u(dxgi:%u)", gi, unsigned(gs.index_type),
                                  gs.guest_index_format, unsigned(vg.geometry.triangles.indexType),
                                  gm_meta.guest_index_format);
                    return buf;
                }
                const bool has_xf = (vg.geometry.triangles.transformData.deviceAddress != 0);
                if (gs.has_transform != has_xf) {
                    std::snprintf(buf, sizeof buf, "g%zu.xform=%d->%d", gi, int(gs.has_transform), int(has_xf));
                    return buf;
                }
            }
        }
        return "signature_mismatch";
    };

    auto make_blas_sig =
        [&](VkBuildAccelerationStructureFlagsKHR build_flags, const VkAccelerationStructureGeometryKHR* vk_geoms,
            const VkAccelerationStructureBuildRangeInfoKHR* vk_ranges, const BlasGeomGuestMeta* guest_meta,
            size_t geom_count,
            const VkAccelerationStructureBuildSizesInfoKHR& sizes) -> std::shared_ptr<const BlasBuildSignature> {
        auto sig = std::make_shared<BlasBuildSignature>();
        sig->build_flags = build_flags;
        sig->sizes = sizes;
        sig->geoms.reserve(geom_count);
        for (size_t gi = 0; gi < geom_count; ++gi) {
            const VkAccelerationStructureGeometryKHR& vg = vk_geoms[gi];
            const BlasGeomGuestMeta& gm_meta = guest_meta[gi];
            BlasGeomSignature gs{};
            gs.geometry_type = vg.geometryType;
            gs.flags = vg.flags;
            gs.max_primitive_count = vk_ranges[gi].primitiveCount;
            if (vg.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                gs.vertex_format = vg.geometry.triangles.vertexFormat;
                gs.max_vertex = vg.geometry.triangles.maxVertex;
                gs.vertex_count = gm_meta.vertex_count;
                gs.guest_vertex_format = gm_meta.guest_vertex_format;
                gs.guest_index_format = gm_meta.guest_index_format;
                gs.index_type = vg.geometry.triangles.indexType;
                gs.has_transform = (vg.geometry.triangles.transformData.deviceAddress != 0);
            }
            sig->geoms.push_back(gs);
        }
        return sig;
    };

    // Each unpack writes private storage. Inside one Vulkan build batch all inputs are read together, so
    // geometries with identical shader inputs share the decoded bytes in O(1) across the full batch. A flush clears
    // batch_unpacks and batch_unpack_dedup.
    auto unpack = [&](VkDeviceAddress src, uint32_t elements, uint32_t mode, const char* label) -> VkDeviceAddress {
        const UnpackDedupKey key{src, elements, mode};
        if (auto it = batch_unpack_dedup.find(key); it != batch_unpack_dedup.end())
            return it->second;
        TransientSlice dst{};
        if (!alloc_transient_locked(uint64_t(elements) * 12, 16, false, touched, dst, label))
            return 0;
        batch_unpacks.push_back({src, dst.address, elements, mode});
        batch_unpack_dedup.emplace(key, dst.address);
        return dst.address;
    };

    // Persistent IB cache for static RAGE meshlet IBs (ifmt=53) on ALLOW_UPDATE builds & refits. Avoids re-decoding
    // the same immutable index buffer on frame-1 refit and every subsequent MODE_UPDATE_KHR. Capped at
    // ib_cache_max_bytes_ total; falls back to transient unpack once full.
    auto alloc_ib_cache = [&](VkDeviceSize bytes) -> VkDeviceAddress {
        const VkDeviceSize aligned = align_up(std::max<VkDeviceSize>(bytes, 16), 16);
        if (ib_cache_total_bytes_ + aligned > ib_cache_max_bytes_)
            return 0;
        if (!ib_cache_slab_.buffer || ib_cache_cursor_ + aligned > ib_cache_slab_.size) {
            if (ib_cache_slab_.buffer)
                ib_cache_old_slabs_.push_back(ib_cache_slab_);
            ib_cache_slab_ = {};
            ib_cache_cursor_ = 0;
            const VkDeviceSize slab_size = std::max<VkDeviceSize>(4ull << 20, aligned);
            if (!alloc_buf(slab_size, kDevTransientUsage, false, true, ib_cache_slab_, "RT IB cache"))
                return 0;
        }
        const VkDeviceAddress addr = ib_cache_slab_.address + ib_cache_cursor_;
        ib_cache_cursor_ += aligned;
        ib_cache_total_bytes_ += aligned;
        return addr;
    };

    // Set per-op when the current BLAS is a MODE_UPDATE_KHR refit; IB cache only activates on refits so short-lived
    // BLASes that never refit do not consume persistent ib_cache_ VRAM.
    bool current_op_is_refit = false;
    VaBoundsScope va_bounds_scope{*this};
    const uint64_t cached_done = completed_ ? completed_() : 0;

    auto cache_unpacked_ib = [&](VkDeviceAddress src, uint32_t prims, uint32_t mode, uint64_t guest_ib_va,
                                 uint64_t exact_bytes, const char* label) -> VkDeviceAddress {
        if (current_op_is_refit) {
            const VkDeviceAddress cached = alloc_ib_cache(uint64_t(prims) * 12);
            if (cached) {
                ib_cache_.emplace(IbCacheKey{guest_ib_va, prims, mode},
                                  IbCacheValue{cached, exact_bytes, batch_unmap_seq});
                const uint64_t ib_span = exact_bytes ? exact_bytes : 1ull;
                const uint64_t ib_hi =
                    (guest_ib_va <= UINT64_MAX - ib_span) ? (guest_ib_va + ib_span - 1ull) : UINT64_MAX;
                if (guest_ib_va < ib_va_min_)
                    ib_va_min_ = guest_ib_va;
                if (ib_hi > ib_va_max_)
                    ib_va_max_ = ib_hi;
                va_bounds_scope.expand(guest_ib_va, exact_bytes);
                batch_unpacks.push_back({src, cached, prims, mode});
                batch_unpack_dedup.emplace(UnpackDedupKey{src, prims, mode}, cached);
                return cached;
            }
        }
        return unpack(src, prims, mode, label);
    };

    auto flush_batch = [&]() {
        if (batch.empty())
            return;
        if (!batch_unpacks.empty()) {
            emit_mem_barrier(
                cmd, rt_build_input_src_stages(rt_maintenance1_) & cmd_stages_, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
            if (coalesced_unpack_pipe_ && batch_unpacks.size() >= 2) {
                // Coalesced multi-geometry dispatch: one vkCmdDispatch with a descriptor table.
                const uint32_t entry_count = uint32_t(batch_unpacks.size());
                const VkDeviceSize table_bytes = uint64_t(entry_count) * sizeof(CoalescedUnpackEntry);
                TransientSlice table_slice{};
                if (alloc_transient_locked(table_bytes, 16, true, touched, table_slice, "RT coalesced table")) {
                    auto* entries = reinterpret_cast<CoalescedUnpackEntry*>(table_slice.map);
                    uint32_t total_threads = 0;
                    for (uint32_t ei = 0; ei < entry_count; ++ei) {
                        const auto& up = batch_unpacks[ei];
                        entries[ei] = {up.src_addr, up.dst_addr, up.count, up.mode_flags, total_threads, 0};
                        total_threads += up.count;
                    }
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, coalesced_unpack_pipe_);
                    CoalescedUnpackPush push{table_slice.address, entry_count, 0};
                    vkCmdPushConstants(cmd, coalesced_unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                       &push);
                    vkCmdDispatch(cmd, (total_threads + 127u) / 128u, 1, 1);
                    stat_add_locked(stats_.unpack_coalesced_batches, 1);
                } else {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipe_);
                    for (const auto& up : batch_unpacks) {
                        vkCmdPushConstants(cmd, unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(up), &up);
                        vkCmdDispatch(cmd, (up.count + 63u) / 64u, 1, 1);
                    }
                }
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipe_);
                for (const auto& up : batch_unpacks) {
                    vkCmdPushConstants(cmd, unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(up), &up);
                    vkCmdDispatch(cmd, (up.count + 63u) / 64u, 1, 1);
                }
            }
            // Narrow post-unpack barrier strictly to AS_BUILD (no spurious COMPUTE -> COMPUTE stall; matches
            // record_tlas_batch_locked's patch->build barrier). Any subsequent batch's unpack/build emits its own
            // pre-barrier covering COMPUTE_SHADER_BIT.
            emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);
            stat_add_locked(stats_.unpack_batches, 1);
            stat_add_locked(stats_.unpack_dispatches, batch_unpacks.size());
        } else {
            // No compute unpack runs for this batch: narrow dstStageMask strictly to AS_BUILD.
            emit_mem_barrier(cmd, rt_build_input_src_stages(rt_maintenance1_) & cmd_stages_,
                             VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                 VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
        }

        size_t pin_count = batch_displaced.size();
        {
            auto& bgis = blas_scratch_bgis_;
            auto& p_ranges = blas_scratch_p_ranges_;
            bgis.clear();
            p_ranges.clear();
            bgis.reserve(batch.size());
            p_ranges.reserve(batch.size());
            for (auto& e : batch) {
                e.bgi.pGeometries = batch_geoms.data() + e.geom_offset;
                bgis.push_back(e.bgi);
                p_ranges.push_back(batch_ranges.data() + e.geom_offset);
                pin_count += e.src_obj ? 2u : 1u;
            }
            fn_cmd_build_as_(cmd, uint32_t(bgis.size()), bgis.data(), p_ranges.data());
        }
        stat_add_locked(stats_.blas_build_batches, 1);

        emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                         rt_as_consumer_stages(rt_maintenance1_) & cmd_stages_,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);

        // B05: Compaction query ownership. Never reuse a query while an earlier GPU write is in flight; when recycling
        // a completed slot owned by another live BLAS, invalidate that owner's query handle so it falls back to full
        // size. Coalesce contiguous query indices into batched reset/write calls.
        std::vector<std::shared_ptr<NativeAsObj>> pins;
        pins.reserve(pin_count);
        auto& compact_writes = blas_scratch_compact_writes_;
        compact_writes.clear();
        std::vector<uint32_t> leased_queries;
        uint64_t n_builds = 0;
        uint64_t n_updates = 0;
        uint64_t n_rebuilds = 0;

        for (auto& e : batch) {
            if (e.dst_obj->allow_compaction && compact_pool_) {
                uint32_t chosen = UINT32_MAX;
                // First pass: prefer a non-in-flight slot with no live owner.
                for (uint32_t qi = 0; qi < kCompactQueries; ++qi) {
                    const uint32_t q = (compact_cursor_ + qi) % kCompactQueries;
                    auto& slot = compact_slots_[q];
                    if (slot.in_flight_leases == 0 && (slot.owner_obj_id == 0 || slot.owner.expired())) {
                        chosen = q;
                        break;
                    }
                }
                // Second pass: recycle oldest non-in-flight slot and explicitly invalidate its live owner.
                if (chosen == UINT32_MAX) {
                    for (uint32_t qi = 0; qi < kCompactQueries; ++qi) {
                        const uint32_t q = (compact_cursor_ + qi) % kCompactQueries;
                        if (compact_slots_[q].in_flight_leases == 0) {
                            chosen = q;
                            break;
                        }
                    }
                }
                if (chosen != UINT32_MAX) {
                    compact_cursor_ = (chosen + 1) % kCompactQueries;
                    auto& slot = compact_slots_[chosen];
                    if (auto prev = slot.owner.lock()) {
                        if (prev->compact_query == chosen && prev->compact_query_gen == slot.gen) {
                            // Before recycling a completed compaction query slot, harvest its ready compacted byte size
                            // onto `prev` so live BLASes never lose compaction across query-pool wraparound.
                            bool harvested = false;
                            if (completed_ && completed_() >= slot.submit_ticket) {
                                VkDeviceSize compacted = 0;
                                if (vkGetQueryPoolResults(device_, compact_pool_, chosen, 1, sizeof(compacted),
                                                          &compacted, sizeof(compacted),
                                                          VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                                    compacted > 0 && compacted <= prev->storage.size) {
                                    prev->cached_compacted_size = compacted;
                                    harvested = true;
                                    stat_add_locked(stats_.compact_queries_harvested, 1);
                                }
                            }
                            prev->compact_query = UINT32_MAX;
                            prev->compact_query_gen = 0;
                            prev->compact_ready_serial = UINT64_MAX;
                            if (!harvested)
                                stat_add_locked(stats_.compact_queries_invalidated, 1);
                        }
                    }
                    slot.owner_obj_id = e.dst_obj->obj_id;
                    slot.gen++;
                    slot.owner = e.dst_obj;
                    slot.submit_ticket = submit_ticket;
                    slot.in_flight_leases++;
                    e.dst_obj->compact_query = chosen;
                    e.dst_obj->compact_query_gen = slot.gen;
                    e.dst_obj->compact_ready_serial = submit_ticket;
                    compact_writes.emplace_back(chosen, e.dst_obj->handle);
                    leased_queries.push_back(chosen);
                } else {
                    // All 256 query slots are concurrently in flight on the GPU: skip writing a query (copy uses full
                    // size).
                    e.dst_obj->compact_query = UINT32_MAX;
                    e.dst_obj->compact_query_gen = 0;
                    e.dst_obj->compact_ready_serial = UINT64_MAX;
                }
            }
            if (e.is_rebuild_from_geometry)
                ++n_rebuilds;
            else if (e.do_update)
                ++n_updates;
            else
                ++n_builds;
            pins.push_back(std::move(e.dst_obj));
            if (e.src_obj)
                pins.push_back(std::move(e.src_obj));
        }
        for (auto& d : batch_displaced)
            if (d)
                pins.push_back(std::move(d));

        if (!compact_writes.empty()) {
            auto& run_handles = blas_scratch_run_handles_;
            run_handles.reserve(compact_writes.size());
            for (size_t ci = 0; ci < compact_writes.size();) {
                const uint32_t first_q = compact_writes[ci].first;
                run_handles.clear();
                run_handles.push_back(compact_writes[ci].second);
                size_t cj = ci + 1;
                while (cj < compact_writes.size() && compact_writes[cj].first == first_q + uint32_t(cj - ci)) {
                    run_handles.push_back(compact_writes[cj].second);
                    ++cj;
                }
                const uint32_t run_len = uint32_t(cj - ci);
                vkCmdResetQueryPool(cmd, compact_pool_, first_q, run_len);
                fn_cmd_write_props_(cmd, run_len, run_handles.data(),
                                    VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, compact_pool_, first_q);
                ci = cj;
            }
        }

        // Pin all batch dst/src/displaced BLASes through GPU completion of this submission in one callback so no VA
        // free or subsequent overwrite can destroy handles while this CB is in flight; pins drop outside mutex_.
        if (!leased_queries.empty()) {
            on_complete.push_back([this, pins = std::move(pins), qs = std::move(leased_queries)]() mutable {
                pins.clear();
                std::lock_guard lk(mutex_);
                if (!ready_)
                    return;
                for (uint32_t q : qs) {
                    if (compact_slots_[q].in_flight_leases > 0)
                        compact_slots_[q].in_flight_leases--;
                }
            });
        } else {
            on_complete.push_back([pins = std::move(pins)]() mutable { pins.clear(); });
        }

        if (n_rebuilds)
            stat_add_locked(stats_.rebuilds_from_geometry, n_rebuilds);
        if (n_updates)
            stat_add_locked(stats_.updates, n_updates);
        if (n_builds)
            stat_add_locked(stats_.builds, n_builds);
        batch.clear();
        batch_geoms.clear();
        batch_ranges.clear();
        batch_guest_meta.clear();
        batch_unpacks.clear();
        batch_unpack_dedup.clear();
        batch_dest_ranges.clear();
        batch_src_vas.clear();
        batch_displaced.clear();
    };

    // A guest PERFORM_UPDATE rewrites an existing BLAS in place (or into a same-sized slot) and never expands its
    // guest footprint beyond src_obj->guest_size. Crucially, when src_obj->guest_size == 0 (e.g. a compacted BLAS
    // whose exact compacted byte size was unavailable on CPU), keep the extent unknown (0 -> point eviction at
    // dest_va only) instead of inflating to an uncompacted prebuild estimate in desc.dest_size, which would falsely
    // evict live neighbors or cause a later neighbor past the true compacted end to evict this BLAS.
    auto resolve_blas_dest_size = [](bool want_update, const NativeAsObj* src_obj,
                                     uint64_t desc_dest_size) -> uint64_t {
        if (want_update && src_obj && !src_obj->is_tlas) {
            if (src_obj->guest_size == 0)
                return 0;
            return desc_dest_size ? std::min(src_obj->guest_size, desc_dest_size) : src_obj->guest_size;
        }
        return desc_dest_size;
    };

    for (size_t oi = 0; oi < count; ++oi) {
        const RtBuildDesc& desc = ops[oi].build;
        if (!desc.dest_va) {
            flush_batch();
            return RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: BLAS build with null dest_va");
        }

        const bool want_update = (desc.inputs_flags & 0x20u) != 0u;
        const uint64_t src_va = desc.source_va ? desc.source_va : desc.dest_va;
        std::shared_ptr<NativeAsObj> src_obj;
        if (want_update) {
            if (auto it = blases_.find(src_va); it != blases_.end())
                src_obj = it->second;
        }
        current_op_is_refit = want_update && src_obj && !src_obj->is_tlas && src_obj->allow_update;
        const uint64_t effective_dest_size =
            resolve_blas_dest_size(want_update && src_va == desc.dest_va, src_obj.get(), desc.dest_size);
        if (!batch.empty()) {
            // O(log N) conflict detection against sorted disjoint batch_dest_ranges and sorted batch_src_vas.
            auto dest_overlaps = [&](uint64_t lo, uint64_t sz) -> bool {
                auto it =
                    std::lower_bound(batch_dest_ranges.begin(), batch_dest_ranges.end(), lo,
                                     [](const std::pair<uint64_t, uint64_t>& r, uint64_t v) { return r.first < v; });
                if (it != batch_dest_ranges.end() && va_ranges_overlap(it->first, it->second, lo, sz))
                    return true;
                if (it != batch_dest_ranges.begin()) {
                    const auto prev = std::prev(it);
                    if (va_ranges_overlap(prev->first, prev->second, lo, sz))
                        return true;
                }
                return false;
            };
            bool conflict =
                dest_overlaps(desc.dest_va, effective_dest_size) || (want_update && dest_overlaps(src_va, 1ull));
            if (!conflict && !batch_src_vas.empty()) {
                auto sit = std::lower_bound(batch_src_vas.begin(), batch_src_vas.end(), desc.dest_va);
                if (sit != batch_src_vas.end() && va_ranges_overlap(*sit, 1ull, desc.dest_va, effective_dest_size))
                    conflict = true;
            }
            if (conflict)
                flush_batch();
        }

        const uint32_t geom_offset = uint32_t(batch_geoms.size());
        const size_t unpack_offset = batch_unpacks.size();
        auto fail_after_flush = [&](RtOpResult err) {
            batch_geoms.resize(geom_offset);
            batch_ranges.resize(geom_offset);
            batch_guest_meta.resize(geom_offset);
            batch_unpacks.resize(unpack_offset);
            flush_batch();
            return err;
        };

        if (desc.geoms.empty()) {
            // Genuine empty BLAS build: emit a valid 0-primitive BLAS at dest_va so active TLAS instances referencing
            // it resolve cleanly and produce misses rather than triggering S04 MissingBlas.
            VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            vg.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            vg.geometry.triangles.vertexStride = 12;
            vg.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
            VkAccelerationStructureBuildRangeInfoKHR ri{};
            batch_geoms.push_back(vg);
            batch_ranges.push_back(ri);
            batch_guest_meta.push_back({});
        }

        for (size_t gi = 0; gi < desc.geoms.size(); ++gi) {
            const RtGeomDesc& g = desc.geoms[gi];
            VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            vg.flags = 0;
            if (g.flags & 0x1u)
                vg.flags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
            if (g.flags & 0x2u)
                vg.flags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;

            VkAccelerationStructureBuildRangeInfoKHR ri{};
            if (g.type == 0u) {
                const auto& t = g.tri;
                const bool flip_winding = (t.vertex_stride & 0x8000u) != 0u;
                BlasTriangleShape shape{};
                RtOpError shape_error = RtOpError::None;
                if (const char* why = blas_triangle_shape(t, shape, shape_error))
                    return fail_after_flush(RtOpResult::fail(
                        shape_error, std::string("RtManager: ") + why +
                                         " (vertex DXGI=" + std::to_string(t.vertex_format) +
                                         " stride=" + std::to_string(t.vertex_stride & 0x7fffu) + ", index DXGI=" +
                                         std::to_string(t.index_format) + ") at dest=" + format_hex(desc.dest_va)));

                if (shape.empty) {
                    // Legal empty triangle geometry (its format still had to be one the build takes).
                    vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    vg.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                    vg.geometry.triangles.vertexFormat = shape.vertex_format;
                    vg.geometry.triangles.vertexStride = shape.vertex_stride;
                    vg.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
                    ri.primitiveCount = 0;
                    batch_geoms.push_back(vg);
                    batch_ranges.push_back(ri);
                    batch_guest_meta.push_back({0u, t.vertex_format, t.index_format});
                    continue;
                }

                uint64_t vb_dev = 0;
                if (shape.quantized) {
                    // RAGE 24-24-16 quantized vertices (8 B/vert + 32 B origin/axis_rot/scale header at VB - 32).
                    const uint64_t q_bytes = uint64_t(t.vertex_count) * 8ull;
                    const uint64_t hdr_dev =
                        (t.vertex_start_va >= 32ull && q_bytes)
                            ? resolve_or_stage_build_input_locked(gm, t.vertex_start_va - 32ull, q_bytes + 32ull, 16,
                                                                  touched, "RT quantized VB staging")
                            : 0;
                    if (!hdr_dev)
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped RAGE quantized VB at " +
                                                                           format_hex(t.vertex_start_va) +
                                                                           " for BLAS " + format_hex(desc.dest_va)));
                    vb_dev = unpack(hdr_dev + 32ull, t.vertex_count, 1u, "RT unpacked RAGE VB");
                    if (!vb_dev)
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: RAGE VB allocation failed"));
                } else {
                    const uint64_t vb_bytes = (uint64_t(t.vertex_count) - 1ull) * shape.vertex_stride +
                                              std::max<uint64_t>(shape.vertex_stride, shape.vertex_elem_bytes);
                    vb_dev = (t.vertex_start_va && vb_bytes)
                                 ? resolve_or_stage_build_input_locked(gm, t.vertex_start_va, vb_bytes, 16, touched,
                                                                       "RT BLAS VB staging")
                                 : 0;
                    if (!vb_dev)
                        return fail_after_flush(RtOpResult::fail(
                            RtOpError::UnmappedInput,
                            "RtManager: unmapped BLAS VB at " + format_hex(t.vertex_start_va) +
                                " (bytes=" + std::to_string(vb_bytes) + ") for BLAS " + format_hex(desc.dest_va)));
                }

                const uint32_t prims = shape.primitive_count;
                uint64_t ib_dev = 0;
                if (shape.meshlet && prims > 0) {
                    // RAGE meshlet index buffer (DXGI_FORMAT_R16_TYPELESS = 53): check the O(1) persistent IB cache
                    // BEFORE probing/resolving guest memory on refits (invalidated by on_va_range_freed on unmap),
                    // avoiding ~3 GpuMemory::state_mu lock acquisitions per cached geometry.
                    const uint32_t ib_mode = flip_winding ? 0x10u : 0u;
                    if (current_op_is_refit) {
                        if (auto it = ib_cache_.find(IbCacheKey{t.index_buffer_va, prims, ib_mode});
                            it != ib_cache_.end()) {
                            stat_add_locked(stats_.unpack_ib_cache_hits, 1);
                            ib_dev = it->second.cached_addr;
                        }
                    }
                    if (!ib_dev) {
                        RageMeshletIbInfo mib{};
                        std::string mib_why;
                        const bool mib_ok = probe_rage_meshlet_ib(gm, t.index_buffer_va, prims, mib, mib_why);
                        if (!mib_ok && rage_meshlet_ib_build_empty(mib, want_update)) {
                            // A zeroed header names no triangles, and a refit whose index buffer (header or
                            // payload) is on an unbound page, or whose header cannot describe it, names a buffer
                            // the game no longer keeps (issues 23 and 17). Build this geometry
                            // empty: the changed signature turns a refit into a full build, so the other
                            // geometries keep their new positions.
                            static std::atomic<uint32_t> logged_zero{0};
                            char q[640];
                            if (logged_zero.fetch_add(1, std::memory_order_relaxed) < 16)
                                DIAG(gpu_bvh_anomaly,
                                     "kind=%s stage=submit dest=%#llx geom=%zu prims=%u ib=%#llx refit=%d "
                                     "action=empty_geometry text=%s",
                                     mib.zero_header     ? "meshlet_ib_zero_header" :
                                     mib.unbound_payload ? "meshlet_ib_unbound_payload_refit" :
                                     mib.implausible_header ? "meshlet_ib_implausible_header_refit" :
                                                           "meshlet_ib_unbound_refit",
                                     static_cast<unsigned long long>(desc.dest_va), gi, prims,
                                     static_cast<unsigned long long>(t.index_buffer_va), int(current_op_is_refit),
                                     diag::quote(q, sizeof q, mib_why.c_str()));
                            vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                            vg.geometry.triangles.sType =
                                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                            vg.geometry.triangles.vertexFormat = shape.vertex_format;
                            vg.geometry.triangles.vertexStride = shape.vertex_stride;
                            vg.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
                            ri.primitiveCount = 0;
                            batch_geoms.push_back(vg);
                            batch_ranges.push_back(ri);
                            batch_guest_meta.push_back({0u, t.vertex_format, t.index_format});
                            continue;
                        }
                        if (!mib_ok) {
                            const char* kind = desc.is_rebuild_from_geometry ? "rehydrate" :
                                               current_op_is_refit ? "refit" : want_update ? "rebuild" : "build";
                            const std::string context = " for BLAS " + format_hex(desc.dest_va) +
                                " stage=submit build=" + kind + " geom=" + std::to_string(gi) +
                                " flags=" + format_hex(desc.inputs_flags) + " prims=" + std::to_string(prims) +
                                " submit_ticket=" + std::to_string(submit_ticket) +
                                " batch_unmap_seq=" + std::to_string(batch_unmap_seq);
                            return fail_after_flush(RtOpResult::fail(RtOpError::UnmappedInput,
                                                                     "RtManager: " + mib_why + context));
                        }
                        const uint64_t src_ib_dev = resolve_or_stage_build_input_locked(
                            gm, t.index_buffer_va, mib.exact_bytes, 16, touched, "RT meshlet IB staging");
                        if (!src_ib_dev)
                            return fail_after_flush(RtOpResult::fail(
                                RtOpError::UnmappedInput, "RtManager: unmapped RAGE meshlet IB at " +
                                                              format_hex(t.index_buffer_va) +
                                                              " (exact_bytes=" + std::to_string(mib.exact_bytes) +
                                                              ") for BLAS " + format_hex(desc.dest_va)));
                        ib_dev = cache_unpacked_ib(src_ib_dev, prims, ib_mode, t.index_buffer_va, mib.exact_bytes,
                                                   "RT unpacked RAGE IB");
                        if (!ib_dev)
                            return fail_after_flush(
                                RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: RAGE IB allocation failed"));
                    }
                } else if (!shape.meshlet && shape.index_type != VK_INDEX_TYPE_NONE_KHR && t.index_count > 0) {
                    const uint64_t ib_bytes = uint64_t(t.index_count) * shape.index_elem_bytes;
                    ib_dev = t.index_buffer_va ? resolve_or_stage_build_input_locked(gm, t.index_buffer_va, ib_bytes,
                                                                                     16, touched, "RT BLAS IB staging")
                                               : 0;
                    if (!ib_dev)
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped BLAS IB at " +
                                                                           format_hex(t.index_buffer_va) +
                                                                           " for BLAS " + format_hex(desc.dest_va)));
                }
                uint64_t xf_dev = 0;
                if (t.transform3x4_va) {
                    xf_dev = resolve_or_stage_build_input_locked(gm, t.transform3x4_va, 48, 16, touched,
                                                                 "RT BLAS transform staging");
                    if (!xf_dev)
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped BLAS transform at " +
                                                                           format_hex(t.transform3x4_va) +
                                                                           " for BLAS " + format_hex(desc.dest_va)));
                }
                vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                vg.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                vg.geometry.triangles.vertexFormat = shape.vertex_format;
                vg.geometry.triangles.vertexData.deviceAddress = vb_dev;
                vg.geometry.triangles.vertexStride = shape.vertex_stride;
                vg.geometry.triangles.maxVertex = t.vertex_count - 1u;
                vg.geometry.triangles.indexType = shape.index_type;
                vg.geometry.triangles.indexData.deviceAddress = ib_dev;
                vg.geometry.triangles.transformData.deviceAddress = xf_dev;
                ri.primitiveCount = prims;
            } else if (g.type == 1u) {
                const auto& a = g.aabb;
                const uint64_t stride = a.aabb_stride ? a.aabb_stride : 24ull;
                uint64_t aabb_dev = 0;
                if (a.aabb_count > 0) {
                    uint64_t aabb_bytes = 0;
                    if (!rt_aabb_array_bytes(a.aabb_count, a.aabb_stride, aabb_bytes))
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: AABB byte extent overflow at " +
                                                                           format_hex(a.aabb_start_va) + " for BLAS " +
                                                                           format_hex(desc.dest_va)));
                    aabb_dev = a.aabb_start_va
                                   ? resolve_or_stage_build_input_locked(gm, a.aabb_start_va, aabb_bytes, 16, touched,
                                                                         "RT BLAS AABB staging")
                                   : 0;
                    if (!aabb_dev)
                        return fail_after_flush(
                            RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped AABB buffer at " +
                                                                           format_hex(a.aabb_start_va) + " for BLAS " +
                                                                           format_hex(desc.dest_va)));
                }
                vg.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                vg.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
                vg.geometry.aabbs.data.deviceAddress = aabb_dev;
                vg.geometry.aabbs.stride = stride;
                ri.primitiveCount = uint32_t(a.aabb_count);
            } else {
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::UnsupportedGeometryType,
                                     "RtManager: unsupported BLAS geometry type=" + std::to_string(g.type) +
                                         " at geom " + std::to_string(gi) + " for BLAS " + format_hex(desc.dest_va)));
            }
            batch_geoms.push_back(vg);
            batch_ranges.push_back(ri);
            if (g.type == 0u)
                batch_guest_meta.push_back({g.tri.vertex_count, g.tri.vertex_format, g.tri.index_format});
            else
                batch_guest_meta.push_back({});
        }

        const uint32_t geom_count = uint32_t(batch_geoms.size()) - geom_offset;
        const VkAccelerationStructureGeometryKHR* op_geoms = batch_geoms.data() + geom_offset;
        const VkAccelerationStructureBuildRangeInfoKHR* op_ranges = batch_ranges.data() + geom_offset;
        const BlasGeomGuestMeta* op_meta = batch_guest_meta.data() + geom_offset;

        // P0-04: Enforce the full immutable Vulkan build signature
        // (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03663, 03664, 03667, 03758, 03759, 03761-03768, 03769) and
        // only issue MODE_UPDATE_KHR when every constraint matches; otherwise fall back cleanly to MODE_BUILD_KHR.
        const VkBuildAccelerationStructureFlagsKHR build_flags =
            blas_vk_build_flags(desc.inputs_flags, allow_position_fetch_, no_update_compaction_);
        if ((build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0)
            stat_add_locked(stats_.blas_fast_build_promoted, 1);

        const bool can_update_src =
            want_update && src_obj && !src_obj->is_tlas && src_obj->allow_update && src_obj->build_sig;
        const bool sig_ok =
            can_update_src && blas_sig_matches(*src_obj->build_sig, build_flags, op_geoms, op_ranges, geom_count);
        if (__builtin_expect(check_invariants_ && want_update && src_obj && !src_obj->is_tlas, 0)) {
            stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
            if (!src_obj->allow_update) {
                report_invariant_violation(InvKind::RefitTopologyMismatch, desc.dest_va, "src_not_allow_update");
            } else if (src_obj->build_sig && !sig_ok) {
                const std::string detail = describe_blas_sig_mismatch(*src_obj->build_sig, build_flags, op_geoms,
                                                                      op_ranges, op_meta, geom_count);
                report_invariant_violation(InvKind::RefitTopologyMismatch, desc.dest_va, detail.c_str());
            }
        }
        // Allow both in-place (src_va == desc.dest_va) and out-of-place (src_va != desc.dest_va) MODE_UPDATE_KHR
        // refits when the source BLAS signature matches: the out-of-place path below allocates/reuses a distinct
        // dst_obj handle, pins src_obj through GPU completion, and never mutates src_obj.
        const bool do_update = can_update_src && sig_ok;
        {
            // DIAGNOSTIC (perf-frametime): what the game asked for, and what the native path did with it.
            RtDiagCounters& dc = rt_diag();
            const auto bump = [](std::atomic<uint64_t>& a, uint64_t n = 1) { a.fetch_add(n, std::memory_order_relaxed); };
            bump(dc.blas_ops);
            if (want_update)
                bump(do_update ? dc.upd_done : dc.upd_fell_back), bump(dc.upd_req);
            else if (blases_.find(desc.dest_va) != blases_.end())
                bump(dc.rebuild_existing);
            if (desc.inputs_flags & 0x1u) {
                bump(dc.au_ops);
                if (desc.inputs_flags & 0x4u)
                    bump(dc.au_fast_trace);
                if (desc.inputs_flags & 0x8u)
                    bump(dc.au_fast_build);
            } else {
                bump(dc.st_ops);
                if (desc.inputs_flags & 0x4u)
                    bump(dc.st_fast_trace);
                if (desc.inputs_flags & 0x8u)
                    bump(dc.st_fast_build);
                if (desc.inputs_flags & 0x2u)
                    bump(dc.st_compact);
            }
            bump(dc.geoms, geom_count);
            for (uint32_t gi = 0; gi < geom_count; ++gi) {
                if (op_geoms[gi].flags & VK_GEOMETRY_OPAQUE_BIT_KHR)
                    bump(dc.geoms_opaque);
                if (op_geoms[gi].geometryType == VK_GEOMETRY_TYPE_AABBS_KHR)
                    bump(dc.geoms_aabb);
            }
        }
        if (!do_update)
            src_obj.reset();

        VkAccelerationStructureBuildGeometryInfoKHR bgi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bgi.flags = build_flags;
        bgi.mode = do_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                             : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = geom_count;
        bgi.pGeometries = op_geoms;

        // vkGetAccelerationStructureBuildSizesKHR ignores mode and returns both scratch sizes. The update
        // compatibility check above already matched every size input against this source's original query.
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        if (do_update) {
            sizes = src_obj->build_sig->sizes;
            stat_add_locked(stats_.blas_build_size_cache_hits, 1);
        } else {
            blas_scratch_max_prims_.clear();
            blas_scratch_max_prims_.reserve(geom_count);
            for (uint32_t gi = 0; gi < geom_count; ++gi)
                blas_scratch_max_prims_.push_back(op_ranges[gi].primitiveCount);
            fn_get_build_sizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi,
                                blas_scratch_max_prims_.data(), &sizes);
            stat_add_locked(stats_.blas_build_size_cache_misses, 1);
        }

        const VkDeviceSize scratch_need = do_update ? sizes.updateScratchSize : sizes.buildScratchSize;
        TransientSlice scratch{};
        if (!alloc_transient_locked(scratch_need, scratch_align_, false, touched, scratch, "BLAS scratch"))
            return fail_after_flush(
                RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: BLAS scratch allocation failed"));

        std::shared_ptr<NativeAsObj> dst_obj;
        // Never mutate a BLAS in-place while a live TLAS or an in-flight submission still pins src_obj. If only
        // blases_, local src_obj, and an unshared cached blas_snapshot_ hold src_obj, in-place update is safe.
        // Note: on steady-state refit frames (frame N+1 refits before frame N+1's TLAS rebuild), frame N's live
        // tlases_[...]->pinned_blases still holds a ref (use_count >= 3), so ping-pong via reusable_blas_pool_ is
        // intentionally taken instead of mutating in-place while frame N's RT shaders may still traverse that TLAS
        // (relaxing this guard would either race on src_obj->device_addr or force a cross-queue RT-reader stall).
        const bool snap_only_here = blas_snapshot_ && blas_snapshot_.use_count() == 1;
        bool in_place_update = do_update && src_va == desc.dest_va && (src_obj.use_count() <= (snap_only_here ? 3 : 2));
        if (__builtin_expect(check_invariants_ && in_place_update, 0)) {
            stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
            const char* conflict = src_obj->evicted_from_map
                                       ? "in_place_evicted_src"
                                       : active_handle_conflict_locked(src_obj->handle,
                                                                       /*include_blases_and_snapshot=*/false);
            if (conflict) {
                const std::string detail = std::string("in_place_refit conflict=") + conflict;
                report_invariant_violation(InvKind::EvictedBlasInTlas, desc.dest_va, detail.c_str());
                // Deliberate checking-mode safety divergence: fall back to out-of-place allocation after reporting
                // the invariant violation so we do not corrupt in-flight GPU memory.
                in_place_update = false;
            }
        }

        if (in_place_update) {
            if (out_in_place_as_update)
                *out_in_place_as_update = true;
            dst_obj = std::move(src_obj);
            dst_obj->guest_size = effective_dest_size;
            dst_obj->gen = ++va_gen_[desc.dest_va];
            dst_obj->created_unmap_seq = batch_unmap_seq;
            dst_obj->last_use_ticket = std::max(dst_obj->last_use_ticket, submit_ticket);
            if (auto bit = blases_.find(desc.dest_va); bit != blases_.end() && bit->second.get() == dst_obj.get())
                upsert_blas_flat_locked(desc.dest_va, bit->second);
            if (__builtin_expect(check_invariants_, 0))
                mark_blas_snapshot_mutated_locked(/*evicted_any=*/false);
            bgi.srcAccelerationStructure = dst_obj->handle;
            bgi.dstAccelerationStructure = dst_obj->handle;
            stat_add_locked(stats_.blas_in_place_updates, 1);
        } else {
            dst_obj = make_as_obj_locked();
            dst_obj->guest_va = desc.dest_va;
            dst_obj->guest_size = effective_dest_size;
            dst_obj->gen = ++va_gen_[desc.dest_va];
            dst_obj->created_unmap_seq = batch_unmap_seq;
            dst_obj->last_use_ticket = submit_ticket;
            dst_obj->is_tlas = false;
            dst_obj->allow_update = (bgi.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0;
            dst_obj->allow_compaction = (bgi.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) != 0;
            if (dst_obj->allow_update)
                dst_obj->build_sig = do_update
                                         ? src_obj->build_sig
                                         : make_blas_sig(build_flags, op_geoms, op_ranges, op_meta, geom_count, sizes);

            // O(1) size-indexed reuse of retired BLAS handles for both MODE_UPDATE_KHR refits and fresh ALLOW_UPDATE
            // builds: VkAccelerationStructureCreateInfoKHR depends only on (buffer, offset, size, type), and pooled
            // entries already reached refcount 0 with completed_() >= last_use_ticket.
            bool pool_hit = false;
            if ((do_update || dst_obj->allow_update) && completed_ && !reusable_blas_pool_.empty()) {
                ReusableBlasEntry re{};
                if (pop_matching_reusable_blas_locked(sizes.accelerationStructureSize, cached_done, desc.dest_va, re)) {
                    dst_obj->handle = re.handle;
                    dst_obj->storage = re.storage;
                    dst_obj->as_create_size = re.as_size;
                    dst_obj->device_addr = re.device_addr;
                    pool_hit = true;
                    stat_add_locked(stats_.blas_pingpong_reuses, 1);
                }
            }

            if (!pool_hit) {
                if (!alloc_as_slice_locked(sizes.accelerationStructureSize, dst_obj->storage))
                    return fail_after_flush(
                        RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: BLAS storage allocation failed"));
                VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                asci.buffer = dst_obj->storage.buffer;
                asci.offset = dst_obj->storage.offset;
                asci.size = sizes.accelerationStructureSize;
                asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                if (fn_create_as_(device_, &asci, nullptr, &dst_obj->handle) != VK_SUCCESS) {
                    free_as_slice_locked(dst_obj->storage);
                    return fail_after_flush(RtOpResult::fail(
                        RtOpError::AllocationFailed, "RtManager: vkCreateAccelerationStructureKHR(BLAS) failed"));
                }
                dst_obj->as_create_size = asci.size;
                VkAccelerationStructureDeviceAddressInfoKHR dai{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
                dai.accelerationStructure = dst_obj->handle;
                dst_obj->device_addr = fn_get_as_addr_(device_, &dai);
            }
            if (do_update) {
                src_obj->last_use_ticket = std::max(src_obj->last_use_ticket, submit_ticket);
                bgi.srcAccelerationStructure = src_obj->handle;
            }
            bgi.dstAccelerationStructure = dst_obj->handle;

            const size_t disp_before = batch_displaced.size();
            evict_overlapping_blases_locked(desc.dest_va, effective_dest_size, batch_displaced);
            auto& slot_ref = blases_[desc.dest_va];
            slot_ref = dst_obj;
            upsert_blas_flat_locked(desc.dest_va, slot_ref);
            if (__builtin_expect(check_invariants_, 0))
                evicted_blas_va_state_.erase(desc.dest_va);
            stat_set_locked(stats_.live_blases, blases_.size());
            va_bounds_scope.expand(desc.dest_va, dst_obj->guest_size);
            mark_blas_snapshot_mutated_locked(/*evicted_any=*/batch_displaced.size() > disp_before);
        }
        bgi.scratchData.deviceAddress = scratch.address;

        PreparedBlas pb{};
        pb.dest_va = desc.dest_va;
        pb.dest_size = effective_dest_size;
        pb.src_va = src_va;
        pb.geom_offset = geom_offset;
        pb.geom_count = geom_count;
        pb.has_src = do_update;
        pb.do_update = do_update;
        pb.is_rebuild_from_geometry = desc.is_rebuild_from_geometry;
        pb.bgi = bgi;
        pb.dst_obj = std::move(dst_obj);
        pb.src_obj = std::move(src_obj);
        auto dit = std::lower_bound(batch_dest_ranges.begin(), batch_dest_ranges.end(), pb.dest_va,
                                    [](const std::pair<uint64_t, uint64_t>& r, uint64_t v) { return r.first < v; });
        batch_dest_ranges.insert(dit, {pb.dest_va, pb.dest_size});
        if (pb.has_src) {
            auto sit = std::lower_bound(batch_src_vas.begin(), batch_src_vas.end(), pb.src_va);
            batch_src_vas.insert(sit, pb.src_va);
        }
        batch.push_back(std::move(pb));
    }

    flush_batch();

    // Synthetic COMPACTED_SIZE postbuild qword writes for wrapper-elided SW BVH builds (GFX_ELIDE_SW_BVH_DISPATCHES=3).
    // Emitted inside the same rt_cb after the native BLAS build batch, strictly ordered before any subsequent guest
    // CopyBufferRegion or CPU readback of the postbuild ring slot.
    bool wrote_any_postbuild = false;
    for (size_t oi = 0; oi < count; ++oi) {
        const RtBuildDesc& desc = ops[oi].build;
        if (!desc.postbuild_compact_va)
            continue;
        if (desc.postbuild_compact_va & 3ull) {
            return RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unaligned postbuild COMPACTED_SIZE VA " +
                                                                  format_hex(desc.postbuild_compact_va));
        }
        const memory::GpuSpan span = gm.try_resolve(desc.postbuild_compact_va, sizeof(uint64_t));
        if (!span.buffer || (span.offset & 3ull) != 0 || span.bytes < sizeof(uint64_t)) {
            return RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped postbuild COMPACTED_SIZE VA " +
                                                                  format_hex(desc.postbuild_compact_va));
        }
        if (!wrote_any_postbuild) {
            // Order prior writers (WAW via MEMORY_WRITE) and prior readers (WAR via execution dependency on
            // rt_build_input_src_stages) before vkCmdUpdateBuffer without an ALL_COMMANDS global stall or MEMORY_READ.
            emit_mem_barrier(cmd, rt_build_input_src_stages(rt_maintenance1_) & cmd_stages_,
                             VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT);
            wrote_any_postbuild = true;
        } else {
            // Order duplicate-destination updates in the same batch against each other for strict syncval cleanliness.
            for (size_t prev = 0; prev < oi; ++prev) {
                const uint64_t pva = ops[prev].build.postbuild_compact_va;
                if (pva && pva < desc.postbuild_compact_va + sizeof(uint64_t) &&
                    desc.postbuild_compact_va < pva + sizeof(uint64_t)) {
                    emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                    break;
                }
            }
        }
        const uint64_t val = desc.postbuild_compact_value;
        vkCmdUpdateBuffer(cmd, span.buffer, span.offset, sizeof(val), &val);
    }
    if (wrote_any_postbuild) {
        // Make synthetic COMPACTED_SIZE qwords visible to subsequent guest CopyBufferRegion / shader reads / CPU
        // readback without ALL_COMMANDS FE WFI or MEMORY_READ TIC/TSC invalidation.
        const VkPipelineStageFlags2 gfx_stages =
            (cmd_stages_ & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) ? graphics_shader_stages_ : VkPipelineStageFlags2{0};
        emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | gfx_stages |
                             VK_PIPELINE_STAGE_2_HOST_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                             VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
    }
    return RtOpResult::success();
}

RtOpResult RtManager::record_copy_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                               uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                               std::vector<std::function<void()>>& on_complete) {
    struct PreparedCopy {
        uint64_t dest_va = 0;
        uint64_t dest_size = 0;
        uint64_t src_va = 0;
        VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
        std::shared_ptr<NativeAsObj> src_obj;
        std::shared_ptr<NativeAsObj> dst_obj;
        std::vector<std::shared_ptr<NativeAsObj>> displaced;
    };

    std::vector<PreparedCopy> batch;
    batch.reserve(count);
    VaBoundsScope va_bounds_scope{*this};

    auto flush_batch = [&]() {
        if (batch.empty())
            return;
        // With VK_KHR_ray_tracing_maintenance1, AS copies run on ACCELERATION_STRUCTURE_COPY_BIT_KHR instead of
        // ACCELERATION_STRUCTURE_BUILD_BIT_KHR so compaction copies can overlap concurrent BVH builds.
        const VkPipelineStageFlags2 copy_stage = rt_maintenance1_
                                                     ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR
                                                     : VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | copy_stage,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, copy_stage,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
        for (const auto& e : batch)
            fn_cmd_copy_as_(cmd, &e.ci);
        emit_mem_barrier(cmd, copy_stage, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                         rt_as_consumer_stages(rt_maintenance1_) & cmd_stages_,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);

        std::vector<std::shared_ptr<NativeAsObj>> pins;
        pins.reserve(batch.size() * 2);
        for (auto& e : batch) {
            if (e.src_obj)
                pins.push_back(std::move(e.src_obj));
            if (e.dst_obj)
                pins.push_back(std::move(e.dst_obj));
            for (auto& d : e.displaced)
                if (d)
                    pins.push_back(std::move(d));
        }
        on_complete.push_back([pins = std::move(pins)]() mutable { pins.clear(); });
        stat_add_locked(stats_.copies, batch.size());
        stat_add_locked(stats_.copy_batches, 1);
        batch.clear();
    };

    for (size_t oi = 0; oi < count; ++oi) {
        const RtCopyDesc& desc = ops[oi].copy;
        if (!desc.dest_va || !desc.src_va) {
            flush_batch();
            return RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: copy with null src_va or dest_va");
        }
        // Check RAW against pending copies before resolving src_obj from blases_.
        if (!batch.empty()) {
            for (const auto& p : batch) {
                if (va_ranges_overlap(p.dest_va, p.dest_size, desc.src_va, 1ull)) {
                    flush_batch();
                    break;
                }
            }
        }
        auto it = blases_.find(desc.src_va);
        if (it == blases_.end() || !it->second || !it->second->handle) {
            flush_batch();
            return RtOpResult::fail(RtOpError::MissingBlas,
                                    "RtManager: copy source BLAS missing at " + format_hex(desc.src_va));
        }
        std::shared_ptr<NativeAsObj> src_obj = it->second;
        const bool want_compact = (desc.mode == 1u);
        // Guest overwrite extent follows guest copy intent (`want_compact`), independent of whether native Vulkan fell
        // back to CLONE_KHR because the source lacked ALLOW_COMPACTION_BIT_KHR: an unknown-size guest COMPACT may write
        // far fewer guest bytes than `src_obj->guest_size`, so keep its guest extent unknown (0 -> point eviction at
        // `dest_va` only) instead of falsely evicting live neighbors past the true compacted end.
        const uint64_t effective_dest_size =
            desc.dest_size ? (src_obj->guest_size ? std::min(desc.dest_size, src_obj->guest_size) : desc.dest_size)
                           : (!want_compact ? src_obj->guest_size : 0);

        if (!batch.empty()) {
            bool conflict = false;
            for (const auto& p : batch) {
                if (va_ranges_overlap(p.dest_va, p.dest_size, desc.dest_va, effective_dest_size) ||
                    va_ranges_overlap(p.src_va, 1ull, desc.dest_va, effective_dest_size)) {
                    conflict = true;
                    break;
                }
            }
            if (conflict)
                flush_batch();
        }

        src_obj->last_use_ticket = std::max(src_obj->last_use_ticket, submit_ticket);

        VkDeviceSize dst_bytes = src_obj->storage.size;
        // P0-04: VUID-VkCopyAccelerationStructureInfoKHR-src-03411 requires COMPACT_KHR only when the source was built
        // with ALLOW_COMPACTION_BIT_KHR; otherwise fall back cleanly to CLONE_KHR at full size.
        const bool do_compact = want_compact && src_obj->allow_compaction;
        if (do_compact) {
            bool used_compacted = false;
            if (src_obj->cached_compacted_size > 0 && src_obj->cached_compacted_size <= src_obj->storage.size) {
                dst_bytes = src_obj->cached_compacted_size;
                used_compacted = true;
            } else {
                const uint32_t q = src_obj->compact_query;
                if (q < kCompactQueries && compact_pool_ && completed_) {
                    const auto& slot = compact_slots_[q];
                    if (slot.owner_obj_id == src_obj->obj_id && slot.gen == src_obj->compact_query_gen &&
                        slot.in_flight_leases == 0 && completed_() >= slot.submit_ticket) {
                        VkDeviceSize compacted = 0;
                        if (vkGetQueryPoolResults(device_, compact_pool_, q, 1, sizeof(compacted), &compacted,
                                                  sizeof(compacted), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                            compacted > 0 && compacted <= src_obj->storage.size) {
                            src_obj->cached_compacted_size = compacted;
                            dst_bytes = compacted;
                            used_compacted = true;
                        }
                    }
                }
            }
            if (!used_compacted)
                stat_add_locked(stats_.compact_fallback_full_size, 1);
        } else if (want_compact) {
            stat_add_locked(stats_.compact_fallback_full_size, 1);
        }

        auto dst_obj = make_as_obj_locked();
        dst_obj->guest_va = desc.dest_va;
        dst_obj->guest_size = effective_dest_size;
        dst_obj->gen = ++va_gen_[desc.dest_va];
        dst_obj->created_unmap_seq = batch_unmap_seq;
        dst_obj->last_use_ticket = submit_ticket;
        dst_obj->is_tlas = src_obj->is_tlas;
        dst_obj->allow_update = src_obj->allow_update;
        dst_obj->allow_compaction = !do_compact && src_obj->allow_compaction;
        dst_obj->build_sig = src_obj->build_sig;
        if (!alloc_as_slice_locked(dst_bytes, dst_obj->storage)) {
            flush_batch();
            return RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: BLAS copy storage allocation failed");
        }
        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = dst_obj->storage.buffer;
        asci.offset = dst_obj->storage.offset;
        asci.size = dst_bytes;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        if (fn_create_as_(device_, &asci, nullptr, &dst_obj->handle) != VK_SUCCESS) {
            free_as_slice_locked(dst_obj->storage);
            flush_batch();
            return RtOpResult::fail(RtOpError::AllocationFailed,
                                    "RtManager: vkCreateAccelerationStructureKHR(copy) failed");
        }
        dst_obj->as_create_size = asci.size;
        VkAccelerationStructureDeviceAddressInfoKHR dai{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        dai.accelerationStructure = dst_obj->handle;
        dst_obj->device_addr = fn_get_as_addr_(device_, &dai);

        VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
        ci.src = src_obj->handle;
        ci.dst = dst_obj->handle;
        ci.mode = do_compact ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                             : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR;

        std::vector<std::shared_ptr<NativeAsObj>> displaced;
        evict_overlapping_blases_locked(desc.dest_va, effective_dest_size, displaced);
        auto& slot_ref = blases_[desc.dest_va];
        slot_ref = dst_obj;
        upsert_blas_flat_locked(desc.dest_va, slot_ref);
        if (__builtin_expect(check_invariants_, 0))
            evicted_blas_va_state_.erase(desc.dest_va);
        stat_set_locked(stats_.live_blases, blases_.size());
        va_bounds_scope.expand(desc.dest_va, dst_obj->guest_size);
        mark_blas_snapshot_mutated_locked(/*evicted_any=*/!displaced.empty());

        PreparedCopy pc{};
        pc.dest_va = desc.dest_va;
        pc.dest_size = effective_dest_size;
        pc.src_va = desc.src_va;
        pc.ci = ci;
        pc.src_obj = std::move(src_obj);
        pc.dst_obj = std::move(dst_obj);
        pc.displaced = std::move(displaced);
        batch.push_back(std::move(pc));
    }

    flush_batch();
    return RtOpResult::success();
}

} // namespace host::gfx
