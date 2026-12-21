#include "bvh_announce.h"
#include "bvh_capture.h"
#ifndef BVH_ANNOUNCE_UNIT_TEST
#include "game_events.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <unordered_map>

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/rt_manager.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"

namespace host::app {

namespace {

std::mutex g_bvh_sizes_mu;
struct BvhExtent {
    uint64_t bytes = 0;
    bool from_build = false;
    uint64_t synthetic_compact = 0; // Synthetic COMPACTED_SIZE qword written to postbuild info (if any).
};
std::unordered_map<uint64_t, BvhExtent> g_bvh_result_sizes;
// Tracks postbuild COMPACTED_SIZE (info_type == 0) output buffer per BLAS and its current exclusive owner so
// wrap_copy_as(COMPACT) can fall back to the postbuild qword only if the ring slot has not been reused.
std::unordered_map<uint64_t, uint64_t> g_bvh_compact_pb_va;
std::unordered_map<uint64_t, uint64_t> g_bvh_pb_slot_owner;
// Tracks BLAS destination VAs recorded on the game thread but not yet admitted by submit_worker: maps dest_va to
// RtManager::va_gen(dest_va) observed at record time. While native_addr(va) == 0 && va_gen(va) == recorded_gen, the
// BLAS build/rehydrate/copy is in flight; once admitted native_addr(va) != 0, and if evicted later va_gen(va) has
// advanced past recorded_gen while native_addr(va) == 0 so already-unpacked streamed BLASes cleanly re-trigger rebuild.
std::unordered_map<uint64_t, uint64_t> g_bvh_in_flight_blas_gen;

// Synthetic COMPACTED_SIZE reported to the game on fresh BLAS builds with COMPACTED_SIZE postbuild info.
// Must be > 0x40 (game compaction threshold at 0x140075240 and 0x14029398f) and 256-byte aligned (D3D12 AS &
// gfxBvh_AllocateOutput alignment). Triggers the game's normal Copy(COMPACT) path, which compacts the real native
// Vulkan BLAS via VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR and frees the large uncompacted guest
// slot-2 BLAS allocation two frames later.
constexpr uint64_t kSyntheticCompactBytes = 256ull;
// NATIV64_VKX_RT=off (host::gfx::rt_off): every size answered and every postbuild size written, the D3D12
// acceleration-structure alignment (VODKA's LARP_RT=off answers the same).
constexpr uint64_t kRtOffBytes = 256ull;
constexpr int32_t kEInvalidArg = static_cast<int32_t>(0x80070057u);

void remember_bvh_size(uint64_t dest, uint64_t bytes, bool from_build, uint64_t synthetic_compact = 0) {
    if (!dest || !bytes)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    g_bvh_result_sizes[dest] = {bytes, from_build, synthetic_compact};
}

void forget_bvh_size(uint64_t va) {
    if (!va)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    g_bvh_result_sizes.erase(va);
}

BvhExtent lookup_bvh_extent(uint64_t va) {
    std::lock_guard lk(g_bvh_sizes_mu);
    const auto it = g_bvh_result_sizes.find(va);
    return it != g_bvh_result_sizes.end() ? it->second : BvhExtent{};
}

void remember_compact_postbuild(uint64_t blas_va, uint64_t pb_va) {
    if (!blas_va || !pb_va)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    g_bvh_compact_pb_va[blas_va] = pb_va;
    g_bvh_pb_slot_owner[pb_va] = blas_va;
}

void forget_compact_postbuild(uint64_t blas_va) {
    if (!blas_va)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    const auto it = g_bvh_compact_pb_va.find(blas_va);
    if (it == g_bvh_compact_pb_va.end())
        return;
    const auto own = g_bvh_pb_slot_owner.find(it->second);
    if (own != g_bvh_pb_slot_owner.end() && own->second == blas_va)
        g_bvh_pb_slot_owner.erase(own);
    g_bvh_compact_pb_va.erase(it);
}

uint64_t lookup_exclusive_compact_postbuild(uint64_t blas_va) {
    std::lock_guard lk(g_bvh_sizes_mu);
    const auto it = g_bvh_compact_pb_va.find(blas_va);
    if (it == g_bvh_compact_pb_va.end())
        return 0;
    const auto own = g_bvh_pb_slot_owner.find(it->second);
    return (own != g_bvh_pb_slot_owner.end() && own->second == blas_va) ? it->second : 0;
}

void note_blas_in_flight(uint64_t blas_va, uint64_t pre_admit_gen) {
    if (!blas_va)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    g_bvh_in_flight_blas_gen[blas_va] = pre_admit_gen;
}

void forget_blas_in_flight(uint64_t blas_va) {
    if (!blas_va)
        return;
    std::lock_guard lk(g_bvh_sizes_mu);
    g_bvh_in_flight_blas_gen.erase(blas_va);
}

bool is_blas_in_flight(uint64_t blas_va, uint64_t current_gen) {
    if (!blas_va)
        return false;
    std::lock_guard lk(g_bvh_sizes_mu);
    const auto it = g_bvh_in_flight_blas_gen.find(blas_va);
    if (it == g_bvh_in_flight_blas_gen.end())
        return false;
    if (it->second == current_gen)
        return true;
    // Generation advanced (admitted and later evicted) -> no longer in flight.
    g_bvh_in_flight_blas_gen.erase(it);
    return false;
}

bool try_read_cpu_bytes(host::gfx::memory::GpuMemory& gm, uint64_t va, void* out, size_t bytes) {
    if (!va || !bytes)
        return false;
    const auto cls = gm.classification_of(va);
    if (cls.row == host::gfx::memory::Row::NotGpu || cls.row == host::gfx::memory::Row::VideoOnly)
        return false;
    if (cls.arena_alias)
        return gm.try_read_alias_bytes(va, bytes, static_cast<uint8_t*>(out));
    bool ok = false;
    bool reserved = false;
    host::mem::with_region(va, [&](const host::mem::Region& r) {
        if (va >= r.base && va + bytes <= r.base + r.size && r.backing != host::mem::Backing::Placeholder &&
            r.vis.cpu != host::mem::CpuAccess::None) {
            ok = true;
            reserved = (r.backing == host::mem::Backing::Reserved);
        }
    });
    if (ok && reserved) {
        const uint64_t p0 = va & ~(host::mem::kPageSize - 1ull);
        const uint64_t p1 = (va + bytes - 1ull) & ~(host::mem::kPageSize - 1ull);
        for (uint64_t p = p0; p <= p1; p += host::mem::kPageSize) {
            if (host::mem::frame_at(p) == 0) {
                ok = false;
                break;
            }
        }
    }
    if (!ok)
        return false;
    std::memcpy(out, reinterpret_cast<const void*>(va), bytes);
    return true;
}

// Reads the exact compacted byte size for CopyRaytracingAccelerationStructure(COMPACT):
//   1) src's completed XboxBvh4Header (+0x00 flags version 6 bottom-level 0x80000006, +0x04 totalSizeIn64BNodes ->
//      (w1 + 1) << 6, identical to GetBVHCompactedSize 26734 and CopyAndCompactBVH 26708);
//   2) else src's remembered postbuild COMPACTED_SIZE qword, only if that ring slot was not reused by a later build.
// Returns 0 only when neither source is readable/populated on the CPU at record time.
uint64_t resolve_compacted_copy_size(host::gfx::memory::GpuMemory& gm, uint64_t src, uint64_t src_sz) {
    uint32_t hdr[2] = {};
    if (try_read_cpu_bytes(gm, src, hdr, sizeof(hdr)) && (hdr[0] & 0x8000ffffu) == 0x80000006u) {
        const uint64_t compacted = (uint64_t(hdr[1]) + 1ull) << 6;
        if (compacted >= 64ull && (src_sz == 0 || compacted <= src_sz))
            return compacted;
    }
    if (const uint64_t pb_va = lookup_exclusive_compact_postbuild(src)) {
        uint64_t compacted = 0;
        if (try_read_cpu_bytes(gm, pb_va, &compacted, sizeof(compacted)) && compacted >= 64ull &&
            (src_sz == 0 || compacted <= src_sz))
            return compacted;
    }
    return 0;
}

// configure_bvh_announce's (the launch configuration's bvh_announce_log, bvh_check_instances).
bool g_announce_log = false, g_check_instances = false;

// XboxBvh4Header word 0 (+0x00) constants verified from XboxBvhBuilder.dll (+0x14746, DecompressHeader 26712 +0x00a4)
// and title.exe (0x140ea6d2d, 0x142490aed, 0x140308f36, 0x1404684e5, 0x1404f9e18):
//   bit 31 (0x80000000): bottom-level AS (BLAS)
//   bit 24 (0x01000000): dehydrated/packed flag (DecompressHeader clears ONLY this bit: w0 & 0xfeffffffu)
//   bit 19 (0x00080000): read by 0x140308f36, 0x1404684e5, 0x1404f9e18 (must be preserved)
//   bit 18 (0x00040000): read by 0x1404684e5 (must be preserved)
//   bits 15..0 (0x0000ffff): XboxBvh4Header format version 6
constexpr uint32_t kBvhHeaderPackedMask = 0x8100ffffu;
constexpr uint32_t kBvhHeaderPackedBlasV6 = 0x81000006u;
constexpr uint32_t kBvhHeaderDehydratedBit = 0x01000000u;
// XboxBvhBuilder.dll+0x1501b computes `(w1 + 1) << 6` in 32-bit eax; any w1 >= 0x03ffffff overflows 32 bits.
constexpr uint32_t kBvhHeaderMaxBlocksMinusOne = 0x03fffffeu;
constexpr uint64_t kBvhHeaderBytes = 64ull;

// Validates a packed XboxBvh4Header (word 0 + word 1) before trusting word 1's serialized byte extent.
// XboxBvhBuilder.dll+0x147a1 rejects the batch with E_INVALIDARG if bit 24 is clear; +0x1501b computes
// `(w1 + 1) << 6` in 32-bit arithmetic. Returns 0 for stale, unpacked, non-v6, or overflowing headers.
uint64_t rehydrate_header_bytes(uint32_t hdr_w0, uint32_t hdr_w1) noexcept {
    if ((hdr_w0 & kBvhHeaderPackedMask) != kBvhHeaderPackedBlasV6)
        return 0ull;
    if (hdr_w1 > kBvhHeaderMaxBlocksMinusOne)
        return 0ull;
    return (uint64_t(hdr_w1) + 1ull) << 6;
}

bool is_cpu_accessible_span(uint64_t va, size_t bytes, bool require_write) noexcept {
    if (!va || !bytes || va > UINT64_MAX - bytes)
        return false;
    bool ok = false;
    bool reserved = false;
    host::mem::with_region(va, [&](const host::mem::Region& r) {
        if (va >= r.base && va + bytes <= r.base + r.size && r.backing != host::mem::Backing::Placeholder &&
            (require_write ? (r.vis.cpu == host::mem::CpuAccess::ReadWrite)
                           : (r.vis.cpu != host::mem::CpuAccess::None))) {
            ok = true;
            reserved = (r.backing == host::mem::Backing::Reserved);
        }
    });
    if (ok && reserved) {
        const uint64_t p0 = va & ~(host::mem::kPageSize - 1ull);
        const uint64_t p1 = (va + bytes - 1ull) & ~(host::mem::kPageSize - 1ull);
        for (uint64_t p = p0; p <= p1; p += host::mem::kPageSize) {
            if (host::mem::frame_at(p) == 0) {
                ok = false;
                break;
            }
        }
    }
    return ok;
}

using AliasToCpuFn = uint64_t (*)(uint64_t gpu_va, uint64_t alias_base, uint64_t alias_size) noexcept;
#ifdef BVH_ANNOUNCE_UNIT_TEST
AliasToCpuFn g_tlas_alias_to_cpu_fn = nullptr;
bool g_tlas_game_events_skip_for_test = false;
#endif

// Resolves the CPU VA and region-clamped byte length for exact TLAS instance publication. Handles both direct
// CPU-mapped buffers (VideoAtEvent / Shared / arena_cpu_view) and streaming-arena GPU aliases (translated to the
// arena CPU view when `alias_to_cpu` is bound). Returns 0 if the target is unmapped, VideoOnly, or not publishable.
uint64_t resolve_tlas_publish_va(host::gfx::memory::GpuMemory& gm, uint64_t va, uint64_t& clamped_bytes,
                                 AliasToCpuFn alias_to_cpu = nullptr) {
    if (!va || !clamped_bytes) {
        clamped_bytes = 0;
        return 0;
    }
    bool in_region = false;
    uint64_t region_base = 0;
    uint64_t region_size = 0;
    host::mem::with_region(va, [&](const host::mem::Region& r) {
        if (va >= r.base && va < r.base + r.size && r.backing != host::mem::Backing::Placeholder) {
            in_region = true;
            region_base = r.base;
            region_size = r.size;
            clamped_bytes = std::min(clamped_bytes, r.base + r.size - va);
        }
    });
    if (!in_region || !clamped_bytes) {
        clamped_bytes = 0;
        return 0;
    }
    const auto cls = gm.classification_of(va);
    if (cls.arena_alias) {
        if (!alias_to_cpu) {
            clamped_bytes = 0;
            return 0;
        }
        const uint64_t cpu_va = alias_to_cpu(va, region_base, region_size);
        if (!cpu_va || !gm.classification_of(cpu_va).arena_cpu_view) {
            clamped_bytes = 0;
            return 0;
        }
        bool cpu_in_region = false;
        host::mem::with_region(cpu_va, [&](const host::mem::Region& r) {
            if (cpu_va >= r.base && cpu_va < r.base + r.size && r.backing != host::mem::Backing::Placeholder) {
                cpu_in_region = true;
                clamped_bytes = std::min(clamped_bytes, r.base + r.size - cpu_va);
            }
        });
        if (!cpu_in_region || !clamped_bytes) {
            clamped_bytes = 0;
            return 0;
        }
        return cpu_va;
    }
    if (cls.row == host::gfx::memory::Row::VideoOnly ||
        (cls.row == host::gfx::memory::Row::NotGpu && !cls.arena_cpu_view)) {
        clamped_bytes = 0;
        return 0;
    }
    return va;
}

// Publishes exact written TLAS instance bytes (num_descs * 64 for descs_layout == 0) so stream.cpu_map_unmap can
// exclude gfxBvh_FillGeometryDescs+0x468 (0x1400758e8, which leaves GfxCpuMapRecord::written_end == 0 and
// otherwise full-fallbacks the entire ~862 KiB buffer capacity).
void publish_tlas_instance_bytes(host::gfx::memory::GpuMemory& gm, uint64_t va, uint64_t bytes, uint64_t caller_pc) {
    uint64_t clamped = bytes;
#ifdef BVH_ANNOUNCE_UNIT_TEST
    const AliasToCpuFn alias_fn = g_tlas_alias_to_cpu_fn;
#else
    const AliasToCpuFn alias_fn = &game_events_translate_gpu_to_cpu_arena_va;
#endif
    const uint64_t pub_va = resolve_tlas_publish_va(gm, va, clamped, alias_fn);
    if (!pub_va || !clamped) {
        const auto cls = gm.classification_of(va);
        DIAG(gpu_degraded,
             "feature=tlas_instance_clip reason=resolve_failed va=0x%llx bytes=%llu row=%d alias=%d caller=0x%llx",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), int(cls.row),
             int(cls.arena_alias), static_cast<unsigned long long>(caller_pc));
        // Exact clipped VA resolution failed while clip_tlas is active: emit a loud diagnostic and fall back to
        // publishing the full requested range (clamped to the enclosing region if mapped) rather than silently
        // publishing nothing.
        uint64_t fb_bytes = bytes;
        host::mem::with_region(va, [&](const host::mem::Region& r) {
            if (va >= r.base && va < r.base + r.size)
                fb_bytes = std::min(fb_bytes, r.base + r.size - va);
        });
        if (va && fb_bytes) {
            gm.publish_event_bytes(va, fb_bytes, host::gfx::memory::EventSource::ExplicitWriteback,
                                   host::gfx::memory::EventTrackPolicy::KeepTracked, caller_pc, 0);
        }
        return;
    }
    gm.publish_event_bytes(pub_va, clamped, host::gfx::memory::EventSource::ExplicitWriteback,
                           host::gfx::memory::EventTrackPolicy::KeepTracked, caller_pc, 0);
}

// bvh_announce_log: one line for each range announced, with what it is, so an address a builder program read
// unannounced can be placed against what the game asked for.
bool announce_log() {
    return g_announce_log;
}

void announce_range(host::gfx::memory::GpuMemory&, uint64_t va, uint64_t bytes, const char* what = "") {
    if (announce_log()) {
        char qw[128];
        DIAG(gpu_bvh_announce, "kind=range what=%s va=%#llx bytes=%#llx", diag::quote(qw, sizeof qw, what ? what : ""),
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    }
}

// What the builder's programs write: the card's bytes are the truth for it from here (GpuMemory::card_writes).
// What the builder's programs write: its pages go up now, and the card's bytes become the truth for it when the
// list the work is recorded into is submitted (host::gfx::note_card_writes).
void announce_written(host::gfx::memory::GpuMemory& gm, void* cmd_list, uint64_t va, uint64_t bytes, const char* what) {
    announce_range(gm, va, bytes, what);
    host::gfx::note_card_writes(cmd_list, va, bytes);
}

// bvh_check_instances: validate TOP_LEVEL InstanceDescs in CPU memory at build time so wild BLAS pointers can be
// distinguished from stale VRAM bytes immediately.
bool check_instances_log() {
    return g_check_instances;
}

void announce_inputs(host::gfx::memory::GpuMemory& gm, const D3D12BuildRaytracingInputs& in, uint64_t dest_va,
                     uint64_t caller_pc, bool rehydrate = false) {
    if (!in.num_descs || !in.descs_ptr)
        return;
    if (in.type == 0u) {
        // TOP_LEVEL: InstanceDescs is an array of 64-byte D3D12_RAYTRACING_INSTANCE_DESC in GPU memory.
        const uint64_t bytes = (in.descs_layout == 1u) ? uint64_t(in.num_descs) * 8ull : uint64_t(in.num_descs) * 64ull;
        announce_range(gm, in.descs_ptr, bytes, "tlas instances");
        // Wave 2B opt-in: publish exact written TLAS instance bytes whenever skip_sw_bvh_rehydrate is active in
        // RtManager OR game_events (so stream.cpu_map_unmap skipping 0x1400758e8 can never split-brain with
        // bvh_announce) AND descs_layout == 0 (contiguous 64 B descs; gfxBvh_FillGeometryDescs always writes 0).
        auto* dev = host::gfx::active_device();
#ifdef BVH_ANNOUNCE_UNIT_TEST
        const bool clip_tlas = (dev && dev->rt_manager().skip_sw_bvh_rehydrate()) || g_tlas_game_events_skip_for_test;
#else
        const bool clip_tlas =
            (dev && dev->rt_manager().skip_sw_bvh_rehydrate()) || game_events_skip_sw_bvh_rehydrate();
#endif
        if (in.descs_layout == 0u && clip_tlas)
            publish_tlas_instance_bytes(gm, in.descs_ptr, bytes, caller_pc);
        if (check_instances_log()) {
            static std::atomic<uint64_t> tlas_builds{0};
            static std::atomic<uint64_t> bad_logged{0};
            static std::mutex small_mu;
            static std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> last_small;
            static uint32_t small_changes = 0;
            const uint64_t bid = tlas_builds.fetch_add(1, std::memory_order_relaxed);
            const auto dcls = gm.classification_of(in.descs_ptr);
            bool descs_readable = false;
            host::mem::with_region(in.descs_ptr, [&](const host::mem::Region& r) {
                if (in.descs_ptr >= r.base && in.descs_ptr + bytes <= r.base + r.size)
                    descs_readable = true;
            });
            if (bid < 4 || (bid % 500 == 0) || in.descs_layout != 0u) {
                DIAG(gpu_bvh_check,
                     "kind=tlas bid=%llu dest=%#llx descs=%#llx row=%d readable=%d n=%u layout=%u flags=%#x pc=%#llx",
                     static_cast<unsigned long long>(bid), static_cast<unsigned long long>(dest_va),
                     static_cast<unsigned long long>(in.descs_ptr), int(dcls.row), int(descs_readable), in.num_descs,
                     in.descs_layout, in.flags, static_cast<unsigned long long>(caller_pc));
            }
            if (descs_readable && in.descs_layout == 0u) {
                const auto* base = reinterpret_cast<const uint8_t*>(in.descs_ptr);
                if (in.num_descs <= 2u) {
                    uint32_t w0[16];
                    std::memcpy(w0, base, 64);
                    const uint64_t b0 = uint64_t(w0[14]) | (uint64_t(w0[15]) << 32);
                    std::lock_guard lk(small_mu);
                    const auto key = std::make_pair(in.descs_ptr, b0);
                    auto it = last_small.find(dest_va);
                    if (small_changes < 40u && (it == last_small.end() || it->second != key)) {
                        last_small[dest_va] = key;
                        ++small_changes;
                        DIAG(gpu_bvh_check,
                             "kind=small_tlas bid=%llu dest=%#llx descs=%#llx n=%u flags=%#x pc=%#llx blas=%#llx "
                             "id_mask=%#x iflags=%#x",
                             static_cast<unsigned long long>(bid), static_cast<unsigned long long>(dest_va),
                             static_cast<unsigned long long>(in.descs_ptr), in.num_descs, in.flags,
                             static_cast<unsigned long long>(caller_pc), static_cast<unsigned long long>(b0), w0[12],
                             w0[13]);
                    }
                }
                for (uint32_t i = 0; i < in.num_descs; ++i) {
                    uint32_t w[16];
                    std::memcpy(w, base + size_t(i) * 64u, 64);
                    const uint32_t mask = (w[12] >> 24) & 0xFFu;
                    const uint64_t blas = uint64_t(w[14]) | (uint64_t(w[15]) << 32);
                    if (!mask || !blas)
                        continue;
                    bool in_reg = false;
                    host::mem::with_region(blas, [&](const host::mem::Region& r) {
                        if (blas >= r.base && blas + 64 <= r.base + r.size)
                            in_reg = true;
                    });
                    if (!in_reg || (blas & 0xFFu) != 0) {
                        const uint64_t n = bad_logged.fetch_add(1, std::memory_order_relaxed);
                        if (n < 16 || (n % 200 == 0)) {
                            DIAG(gpu_bvh_anomaly,
                                 "kind=bad_cpu_instance bid=%llu idx=%u n=%u dest=%#llx descs=%#llx pc=%#llx "
                                 "blas=%#llx in_reg=%d id_mask=%#x iflags=%#x",
                                 static_cast<unsigned long long>(bid), i, in.num_descs,
                                 static_cast<unsigned long long>(dest_va),
                                 static_cast<unsigned long long>(in.descs_ptr),
                                 static_cast<unsigned long long>(caller_pc), static_cast<unsigned long long>(blas),
                                 int(in_reg), w[12], w[13]);
                        }
                    }
                }
            }
        }
        return;
    }
    if (in.type != 1u)
        return;
    // BOTTOM_LEVEL: CPU array (or array of pointers) of 56-byte D3D12_RAYTRACING_GEOMETRY_DESC.
    const auto* arr = reinterpret_cast<const D3D12RaytracingGeometryDesc*>(in.descs_ptr);
    const auto* ptrs = reinterpret_cast<const D3D12RaytracingGeometryDesc* const*>(in.descs_ptr);
    for (uint32_t i = 0; i < in.num_descs; ++i) {
        const D3D12RaytracingGeometryDesc* g = (in.descs_layout == 1u) ? ptrs[i] : &arr[i];
        if (!g)
            continue;
        if (g->type == 0u) {
            const auto& t = g->triangles;
            if (t.transform3x4)
                announce_range(gm, t.transform3x4, 48ull);
            if (t.index_buffer && t.index_count && t.index_format) {
                if (t.index_format == 53u) {
                    host::gfx::RageMeshletIbInfo mib{};
                    std::string why;
                    if (host::gfx::probe_rage_meshlet_ib(gm, t.index_buffer, t.index_count / 3u, mib, why)) {
                        announce_range(gm, t.index_buffer, mib.exact_bytes);
                    } else {
                        static std::atomic<uint32_t> logged_mib{0};
                        if (logged_mib.fetch_add(1, std::memory_order_relaxed) < 16) {
                            char q[640];
                            const char* kind = rehydrate ? "rehydrate" : (in.flags & 0x20u) ? "update" : "build";
                            DIAG(gpu_bvh_anomaly, "kind=meshlet_ib_probe_failed stage=announce build=%s dest=%#llx "
                                 "geom=%u flags=%#x prims=%u pc=%#llx text=%s", kind,
                                 static_cast<unsigned long long>(dest_va), i, in.flags, t.index_count / 3u,
                                 static_cast<unsigned long long>(caller_pc), diag::quote(q, sizeof q, why.c_str()));
                        }
                    }
                } else {
                    const uint64_t elem = (t.index_format == 57u) ? 2ull : 4ull;
                    announce_range(gm, t.index_buffer, uint64_t(t.index_count) * elem);
                }
            }
            if (t.vertex_start && t.vertex_count) {
                // XboxBvhBuilder uses bit 15 (0x8000) of vertex_stride as a winding-flip flag.
                const uint64_t raw_stride = t.vertex_stride & 0x7fffu;
                const uint64_t stride = raw_stride ? raw_stride : 16ull;
                const uint64_t bytes = (uint64_t(t.vertex_count) - 1ull) * stride + std::max<uint64_t>(stride, 16ull);
                // RAGE quantized vertex format (DXGI_FORMAT 16) stores a 32-byte origin/axis/scale header at VB - 32.
                if (t.vertex_format == 16u && t.vertex_start >= 32ull)
                    announce_range(gm, t.vertex_start - 32ull, bytes + 32ull);
                else
                    announce_range(gm, t.vertex_start, bytes);
            }
        } else if (g->type == 1u) {
            const auto& a = g->aabbs;
            uint64_t bytes = 0;
            if (a.aabb_start && a.aabb_count && host::gfx::rt_aabb_array_bytes(a.aabb_count, a.aabb_stride, bytes))
                announce_range(gm, a.aabb_start, bytes);
        }
    }
}

// Shared helper converting guest D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS geometry descriptors
// into host::gfx::RtBuildDesc (used by both build and rebuild-from-geometry paths).
void fill_rt_geom_descs(const D3D12BuildRaytracingInputs& in, host::gfx::RtBuildDesc& rd) {
    if (!in.num_descs || !in.descs_ptr)
        return;
    const auto* arr = reinterpret_cast<const D3D12RaytracingGeometryDesc*>(in.descs_ptr);
    const auto* ptrs = reinterpret_cast<const D3D12RaytracingGeometryDesc* const*>(in.descs_ptr);
    rd.geoms.reserve(in.num_descs);
    for (uint32_t i = 0; i < in.num_descs; ++i) {
        const D3D12RaytracingGeometryDesc* g = (in.descs_layout == 1u) ? ptrs[i] : &arr[i];
        if (!g)
            continue;
        host::gfx::RtGeomDesc rg{};
        rg.type = g->type;
        rg.flags = g->flags;
        if (g->type == 0u) {
            rg.tri = {g->triangles.transform3x4, g->triangles.index_format, g->triangles.vertex_format,
                      g->triangles.index_count,  g->triangles.vertex_count, g->triangles.index_buffer,
                      g->triangles.vertex_start, g->triangles.vertex_stride};
        } else if (g->type == 1u) {
            rg.aabb = {g->aabbs.aabb_count, g->aabbs.aabb_start, g->aabbs.aabb_stride};
        }
        rd.geoms.push_back(rg);
    }
}

// GetRaytracingAccelerationStructurePrebuildInfo answered by the host: the native acceleration structure's sizes for
// D3D12 build inputs whose geometry is already converted (fill_rt_geom_descs), from RtManager::prebuild_sizes (the same
// geometry and build flags the native build gives them, 256-byte aligned). nullptr, or why the native build cannot take
// the inputs (`out` zeroed).
const char* native_prebuild_info(uint32_t inputs_type, uint32_t inputs_flags, uint32_t num_descs,
                                 std::span<const host::gfx::RtGeomDesc> geoms, D3D12RaytracingPrebuildInfo& out) {
    out = {};
    auto* dev = host::gfx::active_device();
    if (!dev || !host::gfx::native_rt_enabled())
        return "native_rt_unavailable";
    host::gfx::RtPrebuildSizes sizes{};
    if (const char* why = dev->rt_manager().prebuild_sizes(inputs_type, inputs_flags, num_descs, geoms, sizes))
        return why;
    out = {sizes.result_bytes, sizes.scratch_bytes, sizes.update_scratch_bytes};
    return nullptr;
}

// Exact byte size of one postbuild info element per GDK 2026.10 Scarlett d3d12_xs.h:24706-24754:
//   0 (COMPACTED_SIZE)        -> 8  (UINT64 CompactedSizeInBytes)
//   1 (TOOLS_VISUALIZATION)   -> 8  (UINT64 DecodedSizeInBytes)
//   2 (SERIALIZATION)         -> 16 (UINT64 SerializedSizeInBytes + UINT64 NumBottomLevelAccelerationStructurePointers)
//   3 (CURRENT_SIZE)          -> 8  (UINT64 CurrentSizeInBytes)
//   0x10 (OFFLINE_STATISTICS) -> 28 (6 * UINT32 + FLOAT)
// Returns 0 for unknown/unsupported info types.
[[maybe_unused]] uint64_t postbuild_info_element_bytes(uint32_t info_type) noexcept {
    switch (info_type) {
    case 0u:
    case 1u:
    case 3u:
        return 8ull;
    case 2u:
        return 16ull;
    case 0x10u:
        return 28ull;
    default:
        return 0ull;
    }
}

[[maybe_unused]] uint64_t postbuild_info_extent_bytes(uint32_t info_type, uint32_t count) noexcept {
    const uint64_t elem = postbuild_info_element_bytes(info_type);
    if (!elem || !count)
        return 0ull;
    if (uint64_t(count) > UINT64_MAX / elem)
        return 0ull;
    return elem * uint64_t(count);
}

[[maybe_unused]] const char* postbuild_info_label(uint32_t info_type) noexcept {
    switch (info_type) {
    case 0u:
        return "build size (compacted)";
    case 1u:
        return "build size (tools visualization)";
    case 2u:
        return "build size (serialization)";
    case 3u:
        return "build size (current)";
    case 0x10u:
        return "build size (offline statistics)";
    default:
        return "build size (unknown)";
    }
}

// Announces exact destination write bytes and (for standalone Emit) source AS reads + packed COMPACTED_SIZE slot
// ownership. Unknown types fall back conservatively to 16 * count (only for non-zero count without overflow) with a
// bounded diagnostic log so an unrecognized future type still claims writes rather than silently dropping them.
template <typename FnWrite, typename FnRead, typename FnTrackCompact>
[[maybe_unused]] void announce_postbuild_into(const D3D12RaytracingPostbuildInfoDesc& desc, uint32_t count,
                                              const uint64_t* source_vas, bool track_compact_sources,
                                              FnWrite&& on_write, FnRead&& on_read, FnTrackCompact&& on_compact) {
    if (!desc.dest_buffer || !count)
        return;
    uint64_t total_bytes = postbuild_info_extent_bytes(desc.info_type, count);
    if (!total_bytes) {
        static std::atomic<uint32_t> unknown_logged{0};
        if (unknown_logged.fetch_add(1, std::memory_order_relaxed) < 8)
            DIAG(gpu_bvh_anomaly, "kind=unknown_postbuild_info info_type=%#x count=%u dest=%#llx", desc.info_type,
                 count, static_cast<unsigned long long>(desc.dest_buffer));
        if (uint64_t(count) <= UINT64_MAX / 16ull)
            total_bytes = uint64_t(count) * 16ull;
    }
    if (total_bytes)
        on_write(desc.dest_buffer, total_bytes, postbuild_info_label(desc.info_type));
    if (source_vas) {
        const uint64_t elem_bytes = postbuild_info_element_bytes(desc.info_type);
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t src_va = source_vas[i];
            if (!src_va)
                continue;
            on_read(src_va);
            if (track_compact_sources && desc.info_type == 0u && elem_bytes == 8ull &&
                uint64_t(i) * 8ull <= UINT64_MAX - desc.dest_buffer)
                on_compact(src_va, desc.dest_buffer + uint64_t(i) * 8ull);
        }
    }
}

const char* rt_supports_blas_geom_reason(const host::gfx::RtGeomDesc& g) noexcept {
    if (g.type == 1u) {
        if (g.aabb.aabb_count > 0u && (!g.aabb.aabb_start_va || (g.aabb.aabb_start_va & 7ull) != 0))
            return "aabb_start_va_invalid";
        if (g.aabb.aabb_stride != 0u && ((g.aabb.aabb_stride & 7ull) != 0 || g.aabb.aabb_stride > UINT32_MAX))
            return "aabb_stride_invalid";
        return nullptr;
    }
    if (g.type != 0u)
        return "unsupported_geom_type";
    switch (g.tri.vertex_format) {
    case 6u:  // R32G32B32_FLOAT
    case 2u:  // R32G32B32A32_FLOAT
    case 10u: // R16G16B16A16_FLOAT
    case 11u: // R16G16B16A16_UNORM
    case 13u: // R16G16B16A16_SNORM
    case 34u: // R16G16_FLOAT
    case 35u: // R16G16_UNORM
    case 37u: // R16G16_SNORM
        break;
    case 16u: // RAGE quantized VB (requires -32B header base)
        if (g.tri.vertex_start_va < 32ull)
            return "quantized_vb_underflow";
        break;
    default:
        return "unsupported_vertex_format";
    }
    switch (g.tri.index_format) {
    case 0u:  // non-indexed
    case 57u: // R16_UINT
    case 42u: // R32_UINT
        break;
    case 53u: // RAGE meshlet IB
        if (!g.tri.index_buffer_va)
            return "meshlet_ib_null";
        break;
    default:
        return "unsupported_index_format";
    }
    return nullptr;
}

[[maybe_unused]] bool rt_supports_blas_geom(const host::gfx::RtGeomDesc& g) noexcept {
    return rt_supports_blas_geom_reason(g) == nullptr;
}

constexpr uint64_t kRtLimit40 = 1ull << 40;
constexpr uint64_t kRtMaxUserVaEnd = 1ull << 47;

bool is_valid_rt_dest_above_40(host::gfx::memory::GpuMemory& gm, uint64_t va, bool is_tlas) noexcept {
    if (!va || (va & 255ull) != 0 || va >= kRtMaxUserVaEnd)
        return false;
    if (va < kRtLimit40)
        return true;
    if (is_tlas) {
        // TLAS SRVs (dim 11) and RtTlasTable require a 40-bit 256B-aligned key via rtas_srv_key().
        const uint64_t key = gm.rtas_srv_key(va);
        return key != 0 && key < kRtLimit40 && (key & 255ull) == 0;
    }
    // BLAS / copy / rehydrate keys are 64-bit in RtManager and rt_patch_*.comp; require a mapped GPU backing.
    const auto cls = gm.classification_of(va);
    return cls.row != host::gfx::memory::Row::NotGpu && cls.row != host::gfx::memory::Row::FrameSource &&
           gm.try_device_address(va, 256ull) != 0;
}

const char* validate_native_rt_build(const D3D12BuildRaytracingDesc& d, const D3D12XboxXdxrStreamDesc* stream_desc,
                                     uint32_t num_postbuild, const D3D12RaytracingPostbuildInfoDesc* postbuild,
                                     const host::gfx::RtBuildDesc& rd, uint64_t prebuild_result_bytes,
                                     bool pb_is_valid_gpu_va, bool dest_va_valid_above_40 = false) noexcept {
    if (stream_desc && stream_desc->size_in_bytes != 0)
        return "stream_desc_unsupported";
    if (!d.dest || (d.dest & 255ull) != 0 || d.dest >= kRtMaxUserVaEnd ||
        (d.dest >= kRtLimit40 && !dest_va_valid_above_40))
        return "dest_va_invalid";
    if (d.inputs.type == 0u) {
        if (d.inputs.descs_layout != 0u)
            return "tlas_descs_layout_unsupported";
        if (num_postbuild != 0u)
            return "tlas_postbuild_unsupported";
        if (d.inputs.num_descs != 0u && !d.inputs.descs_ptr)
            return "tlas_instances_null";
        return nullptr;
    }
    if (d.inputs.type != 1u)
        return "unsupported_inputs_type";
    if (d.inputs.descs_layout > 1u)
        return "blas_descs_layout_unsupported";
    if (d.inputs.num_descs != 0u && (!d.inputs.descs_ptr || rd.geoms.size() != d.inputs.num_descs))
        return "blas_geoms_invalid";
    for (const auto& g : rd.geoms)
        if (const char* why = rt_supports_blas_geom_reason(g))
            return why;
    if (num_postbuild == 0u)
        return nullptr;
    if (num_postbuild == 1u && postbuild && postbuild[0].info_type == 0u && postbuild[0].dest_buffer != 0 &&
        (postbuild[0].dest_buffer & 3ull) == 0 &&
        (prebuild_result_bytes == 0u || prebuild_result_bytes >= kSyntheticCompactBytes) && pb_is_valid_gpu_va)
        return nullptr;
    return "blas_postbuild_unsupported";
}

const char* validate_native_rt_copy(uint64_t dest, uint64_t src, uint32_t mode,
                                    bool dest_va_valid_above_40 = false) noexcept {
    if (!dest || !src || (dest & 255ull) != 0 || dest >= kRtMaxUserVaEnd ||
        (dest >= kRtLimit40 && !dest_va_valid_above_40))
        return "copy_va_invalid";
    if (mode != 0u && mode != 1u)
        return "copy_mode_unsupported";
    return nullptr;
}

const char* validate_native_rt_rehydrate(const D3D12BuildRaytracingDesc& d, uint64_t hdr_cpu, uint32_t hdr_w0,
                                         uint32_t hdr_w1, const host::gfx::RtBuildDesc& rd, bool dest_is_arena_alias,
                                         bool hdr_cpu_writable, bool dest_cpu_writable_64, bool hdr_cpu_readable_64,
                                         bool dest_va_valid_above_40 = false) noexcept {
    if (!d.dest || (d.dest & 255ull) != 0 || d.dest >= kRtMaxUserVaEnd ||
        (d.dest >= kRtLimit40 && !dest_va_valid_above_40))
        return "dest_va_invalid";
    if (!d.source || !hdr_cpu || (hdr_cpu & 3ull) != 0)
        return "source_hdr_invalid";
    if ((hdr_w0 & kBvhHeaderPackedMask) != kBvhHeaderPackedBlasV6)
        return "header_not_packed_v6_blas";
    if (hdr_w1 > kBvhHeaderMaxBlocksMinusOne)
        return "header_blocks_overflow";
    if (d.inputs.type != 1u || d.inputs.descs_layout > 1u || (d.inputs.flags & 0x20u) != 0u)
        return "rehydrate_inputs_unsupported";
    if (d.inputs.num_descs == 0u || !d.inputs.descs_ptr || rd.geoms.size() != d.inputs.num_descs)
        return "rehydrate_geoms_invalid";
    for (const auto& g : rd.geoms)
        if (const char* why = rt_supports_blas_geom_reason(g))
            return why;
    if (d.dest == d.source)
        return hdr_cpu_writable ? nullptr : "rehydrate_inplace_hdr_not_writable";
    if (dest_is_arena_alias)
        return "rehydrate_oop_dest_arena_alias";
    if (!dest_cpu_writable_64)
        return "rehydrate_oop_dest_not_writable";
    if (!hdr_cpu_readable_64)
        return "rehydrate_oop_src_not_readable";
    return nullptr;
}

// Synthesizes the exact CPU-read XboxBvh4Header unpacked state matching XboxBvhBuilder.dll DecompressHeader (26712
// +0x00a4: w0 & 0xfeffffffu) directly in CPU memory. All five game CPU readers (0x140ea6d2d, 0x142490aed,
// 0x140308f36, 0x1404684e5, 0x1404f9e18) read ONLY word 0 bits {18, 19, 24}; clearing bit 24 atomically preserves
// bits 0..23 and 25..31 (and word 1 totalSizeIn64BNodes) verbatim.
void synthesize_rehydrated_bvh_header(const D3D12BuildRaytracingDesc& d, uint64_t hdr_cpu) noexcept {
    if (d.dest == d.source) {
        std::atomic_ref<uint32_t> w0_ref(*reinterpret_cast<uint32_t*>(hdr_cpu));
        w0_ref.fetch_and(~kBvhHeaderDehydratedBit, std::memory_order_release);
    } else {
        uint32_t hdr_copy[kBvhHeaderBytes / sizeof(uint32_t)];
        std::memcpy(hdr_copy, reinterpret_cast<const void*>(hdr_cpu), kBvhHeaderBytes);
        hdr_copy[0] &= ~kBvhHeaderDehydratedBit;
        std::memcpy(reinterpret_cast<uint8_t*>(d.dest) + sizeof(uint32_t), &hdr_copy[1],
                    kBvhHeaderBytes - sizeof(uint32_t));
        std::atomic_ref<uint32_t> dest_w0(*reinterpret_cast<uint32_t*>(d.dest));
        dest_w0.store(hdr_copy[0], std::memory_order_release);
    }
}

[[noreturn]] void stop_unsupported_rt(const char* op, const char* reason, const char* callee, uint64_t caller_pc,
                                      uint64_t dest, uint64_t src, uint32_t flags, uint32_t postbuild, uint32_t mode) {
    DIAG_STOP(gpu_rt_unsupported_op, host::kUnimplementedExitCode,
              "op=%s reason=%s callee=%s caller=%#llx dest=%#llx src=%#llx flags=%#x postbuild=%u mode=%u", op, reason,
              callee, static_cast<unsigned long long>(caller_pc), static_cast<unsigned long long>(dest),
              static_cast<unsigned long long>(src), flags, postbuild, mode);
}

void record_native_build_desc(void* cmd_list, const D3D12BuildRaytracingDesc& d,
                              const D3D12XboxXdxrStreamDesc* stream_desc, uint32_t num_postbuild,
                              const D3D12RaytracingPostbuildInfoDesc* postbuild, uint64_t caller_pc,
                              uint32_t entry_kind, uint32_t batch_index, uint32_t batch_count) {
    if (host::gfx::rt_off()) {
        // Nothing is built (the destination is the minimum host_bvh_prebuild_info gave). A compacted-size or
        // current-size answer still lands where the game reads it, in the list's order, so its compaction path sees
        // the minimum and its Copy(COMPACT) is a no-op (wrap_copy_as).
        auto* dev = host::gfx::active_device();
        for (uint32_t i = 0; cmd_list && postbuild && i < num_postbuild; ++i) {
            const auto& pb = postbuild[i];
            if (!pb.dest_buffer || (pb.info_type != 0u && pb.info_type != 3u))
                continue;
            if (dev)
                announce_written(dev->gpu_memory(), cmd_list, pb.dest_buffer, sizeof(uint64_t), "postbuild (rt off)");
            host::gfx::record_qword_write(cmd_list, pb.dest_buffer, kRtOffBytes);
        }
        return;
    }
    const char* callee = entry_kind == 0u ? "XboxBvhBuilder::BuildRaytracingAccelerationStructure"
                                          : "XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X";
    const bool is_update = (d.inputs.flags & 0x20u) != 0u;
    const char* op_name =
        d.inputs.type == 0u ? (is_update ? "tlas_update" : "tlas_build") : (is_update ? "blas_update" : "blas_build");
    auto* dev = host::gfx::active_device();
    if (!dev || !host::gfx::native_rt_enabled() || !cmd_list)
        stop_unsupported_rt(op_name, !cmd_list ? "null_cmd_list" : "native_rt_unavailable", callee, caller_pc, d.dest,
                            d.source, d.inputs.flags, num_postbuild, 0u);

    auto& gm = dev->gpu_memory();
    host::gfx::RtBuildDesc rd{};
    rd.dest_va = d.dest;
    rd.source_va = d.source;
    rd.inputs_type = d.inputs.type;
    rd.inputs_flags = d.inputs.flags;
    rd.num_descs = d.inputs.num_descs;
    rd.descs_layout = d.inputs.descs_layout;
    if (d.inputs.type == 0u)
        rd.instances_va = d.inputs.descs_ptr;
    else if (d.inputs.type == 1u && d.inputs.descs_layout <= 1u)
        fill_rt_geom_descs(d.inputs, rd);

    // The same answer the game sized its destination with (host_bvh_prebuild_info); an update sizes with ALLOW_UPDATE
    // so its update scratch is populated.
    D3D12RaytracingPrebuildInfo info{};
    const char* size_why = native_prebuild_info(d.inputs.type, d.inputs.flags | (is_update ? 0x1u : 0u),
                                                d.inputs.num_descs, rd.geoms, info);
    const BvhExtent source_extent = is_update ? lookup_bvh_extent(d.source ? d.source : d.dest) : BvhExtent{};
    const uint64_t estimate = std::max<uint64_t>(info.result_data_max_size_bytes, 256ull);
    const uint64_t held = source_extent.bytes;
    const uint64_t sz = held ? std::min(held, estimate) : estimate;
    const uint64_t declared_dest_bytes = d.dest ? sz : 0ull;
    rd.dest_size = d.dest ? (is_update ? (held ? sz : 0ull) : sz) : 0ull;

    const bool pb_valid_gpu_va = num_postbuild == 1u && postbuild && postbuild[0].dest_buffer != 0 &&
                                 gm.classification_of(postbuild[0].dest_buffer).row != host::gfx::memory::Row::NotGpu;
    const bool dest_valid_above_40 = is_valid_rt_dest_above_40(gm, d.dest, d.inputs.type == 0u);
    const char* why = validate_native_rt_build(d, stream_desc, num_postbuild, postbuild, rd,
                                               info.result_data_max_size_bytes, pb_valid_gpu_va, dest_valid_above_40);
    if (!why)
        why = size_why;
    if (why)
        stop_unsupported_rt(op_name, why, callee, caller_pc, d.dest, d.source, d.inputs.flags, num_postbuild, 0u);

    const bool has_synth_pb = (d.inputs.type == 1u && num_postbuild == 1u && postbuild && postbuild[0].info_type == 0u);
    if (d.inputs.type == 0u) {
        // Ensure RtManager's resolve_guest_retained(dest_va, 256) sees the TLAS VA's backing device address key
        // for dual {G, N}/{D, N} RtTlasTable lookup without claiming card writes on the guest buffer.
        //
        // Post-TLAS rotation fixup contract (gfxBvh_SubmitBuildLists 0x143261b87..0x143261cc4, shader 22922
        // CS_InstanceRotationFixup): the game intentionally dispatches shader 22922 AFTER this TLAS build to multiply
        // partition_instance_buffers[p] in place by q^{-1} = B^{-1} for subsequent RT shading SRV readers
        // (gfxBvh_BindRayTracingResources 0x145154210). The TLAS build MUST preserve the earlier pre-fixup view
        // (M_world * B, canceling B^{-1} baked into streamed BLASes at 0x140293331): record_rt_build below places this
        // TLAS op in seg[k].rt_ops and sets split_before_next_work_ = true so CS_InstanceRotationFixup runs in
        // seg[k+1] strictly after rt_cb (with seg_entry's COMPUTE_SHADER|AS_BUILD -> COMPUTE_SHADER WAR barrier).
        announce_range(gm, d.dest, 256ull, "tlas dest key");
    }
    announce_inputs(gm, d.inputs, d.dest, caller_pc);
    if (!is_update) {
        const uint64_t track_bytes = info.result_data_max_size_bytes ? info.result_data_max_size_bytes : estimate;
        remember_bvh_size(d.dest, track_bytes, /*from_build=*/true, has_synth_pb ? kSyntheticCompactBytes : 0ull);
        forget_compact_postbuild(d.dest);
    } else if (held) {
        remember_bvh_size(d.dest, sz, /*from_build=*/source_extent.from_build,
                          has_synth_pb ? kSyntheticCompactBytes : source_extent.synthetic_compact);
    }
    if (has_synth_pb) {
        const uint64_t pb_va = postbuild[0].dest_buffer;
        announce_written(gm, cmd_list, pb_va, sizeof(uint64_t), "postbuild info (synthetic)");
        remember_compact_postbuild(d.dest, pb_va);
        rd.postbuild_compact_va = pb_va;
        rd.postbuild_compact_value = kSyntheticCompactBytes;
    }
    if (auto* cap = active_bvh_capture())
        cap->record_build(make_live_bvh_mem_access(gm), entry_kind, cmd_list, batch_index, batch_count, d, stream_desc,
                          num_postbuild, postbuild, info, declared_dest_bytes, caller_pc);
    if (d.inputs.type == 1u)
        note_blas_in_flight(d.dest, dev->rt_manager().va_gen(d.dest));
    host::gfx::record_rt_build(cmd_list, std::move(rd));
    dev->rt_manager().count_sw_bvh_wrapper_elision(
        /*tlas=*/d.inputs.type == 0u ? 1ull : 0ull,
        /*blas=*/(d.inputs.type == 1u && !is_update) ? 1ull : 0ull,
        /*refit=*/(d.inputs.type == 1u && is_update) ? 1ull : 0ull,
        /*copy=*/0ull,
        /*postbuild=*/has_synth_pb ? 1ull : 0ull);
}

GFX_MS_ABI void wrap_build_single(void* /*builder*/, void* cmd_list, const D3D12BuildRaytracingDesc* desc,
                                  uint32_t num_postbuild, const D3D12RaytracingPostbuildInfoDesc* postbuild) {
    if (!desc)
        return;
    record_native_build_desc(cmd_list, *desc, nullptr, num_postbuild, postbuild,
                             reinterpret_cast<uint64_t>(__builtin_return_address(0)), 0, 0, 1);
}

GFX_MS_ABI void wrap_build_batched2x(void* /*builder*/, void* cmd_list, uint32_t num_descs,
                                     const D3D12XboxBuildRaytracingBatchedDesc2* descs) {
    if (!descs || num_descs == 0)
        return;
    const uint64_t pc = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    for (uint32_t i = 0; i < num_descs; ++i) {
        const auto& d = descs[i];
        record_native_build_desc(cmd_list, d.desc, &d.stream_desc, d.num_postbuild_info_descs, d.postbuild_info_descs,
                                 pc, 1, i, num_descs);
    }
}

GFX_MS_ABI int32_t wrap_rehydrate_batched2x(void* /*builder*/, void* cmd_list, uint32_t num_descs,
                                            const D3D12BuildRaytracingDesc* descs, const uint64_t* src_addrs) {
    if (!descs || num_descs == 0)
        return 0;
    const uint64_t pc = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    constexpr const char* kCallee = "XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X";
    auto* dev = host::gfx::active_device();
    if (!dev || !host::gfx::native_rt_enabled() || !cmd_list)
        stop_unsupported_rt("rehydrate", !cmd_list ? "null_cmd_list" : "native_rt_unavailable", kCallee, pc,
                            descs[0].dest, descs[0].source, descs[0].inputs.flags, 0u, 0u);

    auto& gm = dev->gpu_memory();
    auto* cap = active_bvh_capture();

    std::vector<uint64_t> dest_sizes(num_descs, 0ull);
    std::vector<uint64_t> hdr_cpus(num_descs, 0ull);
    std::vector<uint8_t> hdr_readables(num_descs, 0u);
    std::vector<host::gfx::RtBuildDesc> rt_builds(num_descs);

    // Pass 1: validate every descriptor atomically before mutating any guest header or recording any native op.
    // A readable header that is not a packed v6 BLAS returns E_INVALIDARG across the whole batch (matching
    // XboxBvhBuilder.dll+0x14746) without modifying any entry; any other unsupported descriptor stops loudly.
    for (uint32_t i = 0; i < num_descs; ++i) {
        const auto& d = descs[i];
        const uint64_t hdr_cpu = src_addrs ? src_addrs[i] : d.source;
        hdr_cpus[i] = hdr_cpu;
        uint32_t hdr_w[2] = {};
        bool hdr_cpu_direct_readable = false;
        bool hdr_readable = false;
        uint64_t hdr_src_bytes = 0;
        if (hdr_cpu) {
            hdr_cpu_direct_readable = is_cpu_accessible_span(hdr_cpu, sizeof(hdr_w), /*require_write=*/false);
            if (hdr_cpu_direct_readable) {
                std::memcpy(hdr_w, reinterpret_cast<const void*>(hdr_cpu), sizeof(hdr_w));
                hdr_readable = true;
            } else if (!src_addrs && try_read_cpu_bytes(gm, d.source, hdr_w, sizeof(hdr_w))) {
                hdr_readable = true;
            }
            if (hdr_readable) {
                hdr_readables[i] = 1u;
                hdr_src_bytes = rehydrate_header_bytes(hdr_w[0], hdr_w[1]);
            }
        }
        host::gfx::RtBuildDesc rd{};
        rd.dest_va = d.dest;
        rd.source_va = d.source;
        rd.inputs_type = 1u;
        rd.inputs_flags = d.inputs.flags;
        rd.num_descs = d.inputs.num_descs;
        rd.descs_layout = d.inputs.descs_layout;
        if (d.inputs.type == 1u && d.inputs.descs_layout <= 1u)
            fill_rt_geom_descs(d.inputs, rd);
        // Without a readable packed header, the larger of the native size of the geometry and any extent held at the
        // source (an unsizable descriptor stops below as unsupported).
        D3D12RaytracingPrebuildInfo info{};
        if (!hdr_src_bytes && d.inputs.num_descs)
            (void)native_prebuild_info(1u, d.inputs.flags, d.inputs.num_descs, rd.geoms, info);
        const uint64_t dest_sz =
            hdr_src_bytes ? hdr_src_bytes
                          : std::max<uint64_t>(info.result_data_max_size_bytes, lookup_bvh_extent(d.source).bytes);
        dest_sizes[i] = dest_sz;
        rd.dest_size = dest_sz;

        if (hdr_readable &&
            ((hdr_w[0] & kBvhHeaderPackedMask) != kBvhHeaderPackedBlasV6 || hdr_w[1] > kBvhHeaderMaxBlocksMinusOne)) {
            if (cap) {
                for (uint32_t j = 0; j < num_descs; ++j) {
                    const auto& dj = descs[j];
                    const uint64_t hcpu = src_addrs ? src_addrs[j] : 0;
                    const uint64_t hsz = (hcpu && hdr_readables[j]) ? dest_sizes[j] : 0ull;
                    cap->record_rehydrate(make_live_bvh_mem_access(gm), cmd_list, j, num_descs, dj, hcpu, hsz,
                                          dest_sizes[j], kEInvalidArg, pc);
                }
            }
            return kEInvalidArg;
        }

        const auto dest_cls = d.dest ? gm.classification_of(d.dest) : host::gfx::memory::Classification{};
        const bool in_place = (d.dest == d.source);
        const bool hdr_writable =
            in_place && hdr_cpu_direct_readable && is_cpu_accessible_span(hdr_cpu, sizeof(uint32_t), true);
        const bool dest_writable_64 =
            !in_place && !dest_cls.arena_alias && is_cpu_accessible_span(d.dest, kBvhHeaderBytes, true);
        const bool hdr_readable_64 =
            !in_place && hdr_cpu_direct_readable && is_cpu_accessible_span(hdr_cpu, kBvhHeaderBytes, false);

        const bool dest_valid_above_40 = is_valid_rt_dest_above_40(gm, d.dest, /*is_tlas=*/false);
        const char* why =
            hdr_cpu_direct_readable
                ? validate_native_rt_rehydrate(d, hdr_cpu, hdr_w[0], hdr_w[1], rd, dest_cls.arena_alias, hdr_writable,
                                               dest_writable_64, hdr_readable_64, dest_valid_above_40)
                : "source_hdr_not_cpu_readable";
        if (why)
            stop_unsupported_rt("rehydrate", why, kCallee, pc, d.dest, d.source, d.inputs.flags, 0u, 0u);

        rt_builds[i] = std::move(rd);
    }

    // Pass 2: record capture (before clearing bit 24), synthesize CPU header, announce inputs, and batch native builds.
    for (uint32_t i = 0; i < num_descs; ++i) {
        const auto& d = descs[i];
        const uint64_t dest_sz = dest_sizes[i];
        if (cap) {
            const uint64_t hcpu = src_addrs ? src_addrs[i] : 0;
            const uint64_t hsz = (hcpu && hdr_readables[i]) ? dest_sz : 0ull;
            cap->record_rehydrate(make_live_bvh_mem_access(gm), cmd_list, i, num_descs, d, hcpu, hsz, dest_sz, 0, pc);
        }
        // Bracket the CPU-only Xbox header write with host_write_begin/end(written=false) so --checking write guards
        // on ArenaHeap pages are disarmed during our synthesis (the GPU never reads the Xbox BVH header; zero-cost
        // no-op when --no-checking).
        const uint64_t hdr_write_va = (d.dest == d.source) ? hdr_cpus[i] : d.dest;
        const uint64_t hdr_write_bytes = (d.dest == d.source) ? sizeof(uint32_t) : kBvhHeaderBytes;
        const uint64_t hw_tok = gm.host_write_begin(hdr_write_va, hdr_write_bytes);
        synthesize_rehydrated_bvh_header(d, hdr_cpus[i]);
        gm.host_write_end(hw_tok, /*written=*/false);
        announce_inputs(gm, d.inputs, d.dest, pc, true);
        remember_bvh_size(d.dest, dest_sz, /*from_build=*/false, 0ull);
        forget_compact_postbuild(d.dest);
    }
    // rt_off: the headers above still read as rehydrated, but no structure is made on the card.
    for (uint32_t i = 0; i < num_descs && !host::gfx::rt_off(); ++i) {
        note_blas_in_flight(rt_builds[i].dest_va, dev->rt_manager().va_gen(rt_builds[i].dest_va));
        host::gfx::record_rt_rebuild_from_geometry(cmd_list, std::move(rt_builds[i]));
    }
    dev->rt_manager().count_sw_bvh_wrapper_elision(0, 0, 0, 0, 0, num_descs);
    return 0;
}

// XboxBvhBuilder is three owning pointers (0x18 bytes, the game's sysMemAllocator_Alloc16(0x18) at 0x142479430).
// The stock constructor (XboxBvhBuilder.dll+0x21330) fills them with the LBVH/refit/copy recorders, creating 17 root
// signatures and 52 compute pipelines through device slots 16/62, which only the recording exports (all replaced here)
// ever dispatch; the host builder owns nothing, so it is constructed empty: exactly the stock constructor's first three
// stores, nothing created.
constexpr size_t kXboxBvhBuilderBytes = 0x18;

GFX_MS_ABI void* host_bvh_builder_construct(void* self, void* /*device*/, bool /*skip_lbvh*/) {
    std::memset(self, 0, kXboxBvhBuilderBytes);
    return self;
}

// The stock destructor (+0x21590) releases the three members; the empty builder owns nothing.
GFX_MS_ABI void host_bvh_builder_destruct(void* self) {
    std::memset(self, 0, kXboxBvhBuilderBytes);
}

// XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo (+0x21880, sized by +0x11b80 for the DLL's own BVH4
// format): answers with the native Vulkan acceleration structure's sizes (native_prebuild_info), which the game
// allocates its BLAS/TLAS output and build scratch from (gfxBvh_FillGeometryDescs 0x14007595c,
// gfxBvhBuilder_GetPrebuildInfoFromGeometry 0x144ee2b31, gfxBvhBuilder_GetPrebuildInfoMorton64 0x1456ac171; all three
// pass no stream descriptor, and the stock code never reads `this`). Inputs the native build cannot take (where the DLL
// throws E_INVALIDARG or the build would stop) stop loudly here, naming the caller.
GFX_MS_ABI void host_bvh_prebuild_info(void* /*builder*/, const D3D12BuildRaytracingInputs* inputs,
                                       const D3D12XboxXdxrStreamDesc* stream_desc, D3D12RaytracingPrebuildInfo* out) {
    const uint64_t pc = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    constexpr const char* kCallee = "XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo";
    const char* why = nullptr;
    D3D12RaytracingPrebuildInfo info{};
    if (host::gfx::rt_off() && inputs && out) {
        *out = {kRtOffBytes, kRtOffBytes, kRtOffBytes};
        return;
    }
    if (!inputs || !out)
        why = "null_inputs_or_info";
    else if (stream_desc && stream_desc->size_in_bytes != 0)
        why = "stream_desc_unsupported";
    else if (inputs->type == 0u && inputs->descs_layout != 0u)
        why = "tlas_descs_layout_unsupported";
    else if (inputs->type == 1u && (inputs->descs_layout > 1u || (inputs->num_descs != 0u && !inputs->descs_ptr)))
        why = "blas_geoms_invalid";
    if (!why) {
        host::gfx::RtBuildDesc rd{};
        if (inputs->type == 1u)
            fill_rt_geom_descs(*inputs, rd);
        if (inputs->type == 1u && rd.geoms.size() != inputs->num_descs)
            why = "blas_geoms_invalid";
        else
            why = native_prebuild_info(inputs->type, inputs->flags, inputs->num_descs, rd.geoms, info);
    }
    if (why)
        stop_unsupported_rt("prebuild_info", why, kCallee, pc, 0, 0, inputs ? inputs->flags : 0u, 0u, 0u);
    *out = info;
}

// XboxBvhBuilder::Set64BitMortonCodes (+0x21bd0) only stores the DLL-global flag its own sizing and LBVH build read
// (gfx_bvh_use_64bit_morton_codes); native sizes and builds do not depend on it.
GFX_MS_ABI void host_bvh_set_64bit_morton_codes(void* /*builder*/, bool /*enable*/) {}

GFX_MS_ABI void wrap_copy_as(void*, void* cmd_list, uint64_t dest, uint64_t src, uint32_t mode) {
    const uint64_t pc = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    constexpr const char* kCallee = "XboxBvhBuilder::CopyRaytracingAccelerationStructure";
    if (host::gfx::rt_off())
        return; // nothing was built to copy (record_native_build_desc)
    auto* dev = host::gfx::active_device();
    if (!dev || !host::gfx::native_rt_enabled() || !cmd_list)
        stop_unsupported_rt("copy_as", !cmd_list ? "null_cmd_list" : "native_rt_unavailable", kCallee, pc, dest, src,
                            0u, 0u, mode);
    auto& gm = dev->gpu_memory();
    const bool dest_valid_above_40 = is_valid_rt_dest_above_40(gm, dest, /*is_tlas=*/false);
    if (const char* why = validate_native_rt_copy(dest, src, mode, dest_valid_above_40))
        stop_unsupported_rt("copy_as", why, kCallee, pc, dest, src, 0u, 0u, mode);
    const auto source_extent = lookup_bvh_extent(src);
    const uint64_t src_sz = source_extent.bytes;
    uint64_t copy_dest_sz = 0;
    if (mode == 0u) {
        copy_dest_sz = src_sz;
    } else {
        copy_dest_sz = source_extent.synthetic_compact ? source_extent.synthetic_compact
                                                       : resolve_compacted_copy_size(gm, src, src_sz);
        if (!copy_dest_sz) {
            static std::atomic<uint32_t> logged_miss{0};
            if (logged_miss.fetch_add(1, std::memory_order_relaxed) < 16)
                DIAG(gpu_bvh_anomaly, "kind=compact_size_unavailable dest=%#llx src=%#llx src_sz=%llu",
                     static_cast<unsigned long long>(dest), static_cast<unsigned long long>(src),
                     static_cast<unsigned long long>(src_sz));
        }
    }
    if (auto* cap = active_bvh_capture()) {
        const uint64_t announce_dest_sz = copy_dest_sz ? copy_dest_sz : src_sz;
        cap->record_copy(make_live_bvh_mem_access(gm), cmd_list, dest, src, mode, announce_dest_sz, pc);
    }
    if (copy_dest_sz)
        remember_bvh_size(dest, copy_dest_sz, /*from_build=*/true, 0ull);
    else
        forget_bvh_size(dest);
    forget_compact_postbuild(dest);
    note_blas_in_flight(dest, dev->rt_manager().va_gen(dest));
    host::gfx::record_rt_copy(cmd_list, {dest, src, mode, copy_dest_sz});
    dev->rt_manager().count_sw_bvh_wrapper_elision(0, 0, 0, /*copy=*/1ull, 0);
}

// Replacement for grcBvhHeader_IsPacked (0x140308f00, sole caller gfxBvh_FindOrQueuePointerKeyedBlas at 0x14029301d and
// 0x1402932f9). Resolves the streamed payload base to its CPU view and embedded header offset (`[+0x20] - [+0x28]`, or
// `0x38` when `[+0x28] > [+0x20]`), giving `hdr_gpu = payload_gpu_va + hdr_off` (stored in `alternate_output` at
// 0x140293695). When a streamed BLAS arrives already unpacked (bit 24 == 0, bit 19 == 0) AND `hdr_gpu` is neither live
// nor in-flight in native Vulkan RT, atomically sets bit 24 on the CPU header and returns true so the game packs its
// geometry descriptors and submits it through RehydrateBvhBatch -> wrap_rehydrate_batched2x (which builds the native
// Vulkan BLAS at `hdr_gpu` and clears bit 24 back to 0).
GFX_MS_ABI bool host_bvh_header_is_packed(uint64_t payload_gpu_va) noexcept {
    if (!payload_gpu_va)
        return false;
    auto* dev = host::gfx::active_device();
    uint64_t cpu_va = payload_gpu_va;
    if (dev) {
        auto& gm = dev->gpu_memory();
        const auto cls = gm.classification_of(payload_gpu_va);
        if (cls.arena_alias) {
            uint64_t region_base = 0;
            uint64_t region_size = 0;
            host::mem::with_region(payload_gpu_va, [&](const host::mem::Region& r) {
                if (payload_gpu_va >= r.base && payload_gpu_va < r.base + r.size &&
                    r.backing != host::mem::Backing::Placeholder) {
                    region_base = r.base;
                    region_size = r.size;
                }
            });
#ifdef BVH_ANNOUNCE_UNIT_TEST
            const AliasToCpuFn alias_fn = g_tlas_alias_to_cpu_fn;
#else
            const AliasToCpuFn alias_fn = &game_events_translate_gpu_to_cpu_arena_va;
#endif
            cpu_va = (alias_fn && region_size) ? alias_fn(payload_gpu_va, region_base, region_size) : 0ull;
            if (!cpu_va) {
                DIAG(gpu_degraded, "feature=bvh_unpacked_streamed reason=alias_translate_failed payload=0x%llx",
                     static_cast<unsigned long long>(payload_gpu_va));
                return false;
            }
        }
    }
    if (!is_cpu_accessible_span(cpu_va, 0x30ull, /*require_write=*/false))
        return false;
    uint64_t v20 = 0;
    uint64_t v28 = 0;
    std::memcpy(&v20, reinterpret_cast<const void*>(cpu_va + 0x20ull), sizeof(v20));
    std::memcpy(&v28, reinterpret_cast<const void*>(cpu_va + 0x28ull), sizeof(v28));
    const uint64_t hdr_off = (v20 >= v28) ? (v20 - v28) : 0x38ull;
    if (cpu_va > UINT64_MAX - hdr_off || payload_gpu_va > UINT64_MAX - hdr_off)
        return false;
    const uint64_t hdr_cpu = cpu_va + hdr_off;
    const uint64_t hdr_gpu = payload_gpu_va + hdr_off;
    if (!is_cpu_accessible_span(hdr_cpu, sizeof(uint32_t), /*require_write=*/false))
        return false;
    uint32_t w0 = 0;
    if ((hdr_cpu & 3ull) == 0)
        w0 = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(hdr_cpu)).load(std::memory_order_acquire);
    else
        std::memcpy(&w0, reinterpret_cast<const void*>(hdr_cpu), sizeof(w0));
    // Exact stock predicate: bit 24 set (packed) and bit 19 clear (eligible).
    if ((w0 & 0x01080000u) == 0x01000000u)
        return true;
    // Bit 19 set -> stock rejects as ineligible.
    if ((w0 & 0x00080000u) != 0u)
        return false;
    // Already-unpacked streamed BLAS (bit 24 == 0, bit 19 == 0): ensure native Vulkan RT actually owns `hdr_gpu`.
    if (!dev || !host::gfx::native_rt_enabled())
        return false;
    if ((w0 & 0x8000ffffu) != 0x80000006u || (hdr_cpu & 3ull) != 0)
        return false;
    if (!is_cpu_accessible_span(hdr_cpu, 2u * sizeof(uint32_t), /*require_write=*/false))
        return false;
    uint32_t w1 = 0;
    std::memcpy(&w1, reinterpret_cast<const void*>(hdr_cpu + sizeof(uint32_t)), sizeof(w1));
    if (w1 > kBvhHeaderMaxBlocksMinusOne)
        return false;
    auto& rtm = dev->rt_manager();
    if (rtm.native_addr(hdr_gpu) != 0) {
        forget_blas_in_flight(hdr_gpu);
        return false;
    }
    if (is_blas_in_flight(hdr_gpu, rtm.va_gen(hdr_gpu)))
        return false;
    if (!is_cpu_accessible_span(hdr_cpu, sizeof(uint32_t), /*require_write=*/true)) {
        DIAG(gpu_degraded,
             "feature=bvh_unpacked_streamed reason=hdr_not_writable payload=0x%llx hdr_gpu=0x%llx hdr_cpu=0x%llx "
             "w0=0x%08x",
             static_cast<unsigned long long>(payload_gpu_va), static_cast<unsigned long long>(hdr_gpu),
             static_cast<unsigned long long>(hdr_cpu), w0);
        return false;
    }
    auto& gm = dev->gpu_memory();
    const uint64_t hw_tok = gm.host_write_begin(hdr_cpu, sizeof(uint32_t));
    std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(hdr_cpu))
        .fetch_or(kBvhHeaderDehydratedBit, std::memory_order_release);
    gm.host_write_end(hw_tok, /*written=*/false);
    announce_range(gm, hdr_gpu, sizeof(uint32_t), "unpacked_streamed_blas_rearm");
    return true;
}

} // namespace

void* bvh_streamed_is_packed_entry() noexcept {
    return reinterpret_cast<void*>(&host_bvh_header_is_packed);
}

#ifndef BVH_ANNOUNCE_UNIT_TEST
void configure_bvh_announce(bool log_ranges, bool check_instances) {
    g_announce_log = log_ranges;
    g_check_instances = check_instances;
}
#endif // BVH_ANNOUNCE_UNIT_TEST

void install_bvh_builder_imports(host::ImportRegistry& registry) {
    // The seven exports title.exe imports (IAT 0x146793f78..0x146793fa8) and the single-descriptor
    // build the DLL exports beside them. One-line names: `native/x imp` reads these binds.
    // clang-format off
    static constexpr const char* kConstruct = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
    static constexpr const char* kDestruct = "??1XboxBvhBuilder@@QEAA@XZ";
    static constexpr const char* kBuildBatched2X = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
    static constexpr const char* kCopyAS = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
    static constexpr const char* kPrebuild = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
    static constexpr const char* kRehydrateBatched2X = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
    static constexpr const char* kSet64BitMortonCodes = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";
    static constexpr const char* kBuildSingle = "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z";
    // clang-format on
    registry.bind("XboxBvhBuilder.dll", kConstruct, reinterpret_cast<void*>(&host_bvh_builder_construct));
    registry.bind("XboxBvhBuilder.dll", kDestruct, reinterpret_cast<void*>(&host_bvh_builder_destruct));
    registry.bind("XboxBvhBuilder.dll", kBuildBatched2X, reinterpret_cast<void*>(&wrap_build_batched2x));
    registry.bind("XboxBvhBuilder.dll", kCopyAS, reinterpret_cast<void*>(&wrap_copy_as));
    registry.bind("XboxBvhBuilder.dll", kPrebuild, reinterpret_cast<void*>(&host_bvh_prebuild_info));
    registry.bind("XboxBvhBuilder.dll", kRehydrateBatched2X, reinterpret_cast<void*>(&wrap_rehydrate_batched2x));
    registry.bind("XboxBvhBuilder.dll", kSet64BitMortonCodes,
                  reinterpret_cast<void*>(&host_bvh_set_64bit_morton_codes));
    registry.bind("XboxBvhBuilder.dll", kBuildSingle, reinterpret_cast<void*>(&wrap_build_single));
}

} // namespace host::app
