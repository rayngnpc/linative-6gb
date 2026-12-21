// Streaming, texture residency, pool/slab, SW decode, and CPU-map hooks (game_events.h).

#include "diag/diag.h"
#include "game_events_internal.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::app {

using ge::ArenaVaDir;
using ge::g_checking_mode;
using ge::g_direct_suffix_wb_size;
using ge::g_direct_suffix_wb_va;
using ge::g_skip_sw_bvh_rehydrate;
using ge::g_state;
using ge::GuestChunkEntry;
using ge::HeldPlaced;
using ge::PostFixupKind;

namespace {

// Streaming-arena bounds for stream.cpu_map_{unmap,track}, bound directly from verified patch targets
// (`stream.placed_chunks` cpu_base/gpu_base and `mem_arena_size` located from `grcTexture_MapCpu`, or explicitly via
// game_events_bind_cpu_map_arena_bounds_for_test). Kept separate from host_ge_placed_{cpu,gpu}_base_ptr so synthetic
// placed_chunks tests cannot leave dangling stack pointers visible to cpu_map hooks.
std::atomic<const uint64_t*> g_cpu_map_arena_cpu_base_ptr{nullptr};
std::atomic<const uint64_t*> g_cpu_map_arena_gpu_base_ptr{nullptr};
std::atomic<const uint64_t*> g_cpu_map_arena_size_ptr{nullptr};

// Returns true when `va` falls inside the streaming arena CPU view or GPU alias, or when arena bounds are incomplete
// (failing open for isolated unit tests / degraded builds). When all three bounds are bound:
//   - Returns false before strPagePool_InitPhysicalPool (0x141e6c110) initializes the arena (cbase == 0 || size == 0).
//   - Returns false for Slot 2 BAR1 VRAM, Pool 0 HostHeap, and committed D3D12 resources.
bool cpu_map_va_in_streaming_arena(uint64_t va) noexcept {
    const uint64_t* const cptr = g_cpu_map_arena_cpu_base_ptr.load(std::memory_order_acquire);
    const uint64_t* const gptr = g_cpu_map_arena_gpu_base_ptr.load(std::memory_order_acquire);
    const uint64_t* const sptr = g_cpu_map_arena_size_ptr.load(std::memory_order_acquire);
    if (!cptr || !gptr || !sptr)
        return true;
    const uint64_t cbase = __atomic_load_n(cptr, __ATOMIC_ACQUIRE);
    const uint64_t size = __atomic_load_n(sptr, __ATOMIC_ACQUIRE);
    if (!cbase || !size)
        return false;
    if (va >= cbase && (va - cbase) < size)
        return true;
    const uint64_t gbase = __atomic_load_n(gptr, __ATOMIC_ACQUIRE);
    if (gbase && va >= gbase && (va - gbase) < size)
        return true;
    return false;
}

// Low4G / Range E suffix safety check for stream.cpu_map_unmap: GpuMemory::publish_event_bytes commits both
// ArenaHeap spans and Range E suffix writes. Keeping Low4G (< 4 GiB) unmaps eligible guarantees a Range E suffix
// mapping can never be dropped while still skipping 100% of Slot 2 (0x16...) and Pool 0 (0x7f...) BAR1/HostHeap maps.
bool cpu_map_va_may_need_unmap_publish(uint64_t va) noexcept {
    if (va < (4ull << 30))
        return true;
    const uint64_t wb = g_direct_suffix_wb_va.load(std::memory_order_acquire);
    const uint64_t sz = g_direct_suffix_wb_size.load(std::memory_order_relaxed);
    if (wb && (va - wb) < sz)
        return true;
    return cpu_map_va_in_streaming_arena(va);
}

// Post-fixup placement hooks: MapDataStore (0x1404659b0), MapTypesStore (0x144e8b270), and MetaDataStore /
// AnimSceneDict (0x142221460) all call pgResourceMap_WritebackPhysical (0x1450f75c0) before fwMapDataStore_ApplyFixups
// (0x140465c20) rewrites pointers inside the placed chunks. Their physical spans wait on the calling thread until the
// respective post-fixup site runs (0x140465a39 / 0x144e8b332 / 0x142221646). Each return PC is bound only when its
// post-fixup patch is applied: otherwise nothing for that store is held.
uint64_t g_map_data_placed_return = 0;
uint64_t g_map_types_placed_return = 0;
uint64_t g_meta_data_placed_return = 0;

PostFixupKind post_fixup_kind_for_return(uint64_t pc) noexcept {
    if (!pc)
        return PostFixupKind::None;
    if (pc == g_map_data_placed_return)
        return PostFixupKind::MapData;
    if (pc == g_map_types_placed_return)
        return PostFixupKind::MapTypes;
    if (pc == g_meta_data_placed_return)
        return PostFixupKind::MetaData;
    return PostFixupKind::None;
}

thread_local HeldPlaced t_held_placed;

void publish_held_placed(HeldPlaced& h) noexcept {
    if (!h.pending)
        return;
    h.pending = false;
    h.kind = PostFixupKind::None;
    if (auto fn = g_state.sink_placed.load(std::memory_order_acquire))
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), h.spans, h.n, h.cls.policy, h.cls.family, h.caller_pc,
           host::gfx::memory::next_event_seq());
}

void publish_held_placed_for_kind(HeldPlaced& h, PostFixupKind expected_kind) noexcept {
    if (!h.pending || h.kind != expected_kind)
        return;
    publish_held_placed(h);
}

} // namespace

uint64_t game_events_map_data_placed_return() noexcept {
    return g_map_data_placed_return;
}

// Globals referenced directly by the assembly stubs in game_events_stubs.S (external linkage so asm binds with (%rip)).
extern "C" {

uint64_t host_ge_placed_resume = 0;
uint64_t host_ge_map_data_resume = 0;
uint64_t host_ge_map_types_resume = 0;
uint64_t host_ge_meta_data_resume = 0;
uint64_t host_ge_small_slab_resume = 0;
const uint64_t* host_ge_placed_cpu_base_ptr = nullptr;
const uint64_t* host_ge_placed_gpu_base_ptr = nullptr;

uint64_t host_ge_release_resume = 0;
uint64_t host_ge_release_helper = 0;

uint64_t host_ge_mip_resume = 0;
uint64_t host_ge_free_mip_resume = 0;

uint64_t host_ge_sw_decode_multi_callee = 0;
uint64_t host_ge_sw_decode_multi_site = 0;
uint64_t host_ge_sw_decode_single_callee = 0;
uint64_t host_ge_sw_decode_single_site = 0;

uint64_t host_ge_cpu_map_unmap_resume = 0;
uint64_t host_ge_cpu_map_unmap_bink_start = 0;
uint64_t host_ge_cpu_map_unmap_bink_end = 0;
uint64_t host_ge_cpu_map_unmap_bvh_tlas_return = 0;
uint64_t host_ge_cpu_map_track_bink_start = 0;
uint64_t host_ge_cpu_map_track_bink_end = 0;

const uint64_t* host_ge_pool_free_cpu_base_ptr = nullptr;
uint64_t host_ge_pool_free_resume = 0;
const uint64_t* host_ge_place_resource_used_ptr = nullptr;
const uint64_t* host_ge_place_resource_peak_ptr = nullptr;
uint64_t host_ge_place_resource_resume = 0;

void host_ge_placed_chunks_stub();
void host_ge_release_subpages_stub();
void host_ge_map_data_post_fixup_stub();
void host_ge_map_types_post_fixup_stub();
void host_ge_meta_data_post_fixup_stub();
void host_ge_release_small_slab_stub();
void host_ge_free_mip_block_stub();
void host_ge_pool_free_stub();
void host_ge_place_resource_stub();
void host_ge_mip_residency_stub();
void host_ge_sw_decode_multi_stub();
void host_ge_sw_decode_single_stub();
void host_ge_cpu_map_unmap_stub();
void host_ge_cpu_map_track_stub();

// C++ observers invoked from the assembly stubs under Microsoft x64 ABI (compiler automatically preserves
// rbx, rbp, rdi, rsi, r12-r15, xmm6-15; stubs save/restore rax, rcx, rdx, r8-r11, xmm0-5, RFLAGS and RSP).
__attribute__((ms_abi)) void host_ge_on_placed_chunks(const uint8_t* map, uint64_t return_pc) noexcept {
    g_state.placed_calls.fetch_add(1, std::memory_order_relaxed);
    // Spans still held from this thread's last MapDataStore placement mean its fixups site was not reached: publish
    // them now, before anything newer, so no placement is ever dropped.
    if (__builtin_expect(t_held_placed.pending, 0)) {
        g_state.map_data_late_flush.fetch_add(1, std::memory_order_relaxed);
        publish_held_placed(t_held_placed);
    }
    if (!map)
        return;
    const uint32_t v_count = map[0];
    const uint32_t p_count = map[1];
    const auto* entries = reinterpret_cast<const GuestChunkEntry*>(map + 0x10);

    // Copy span VALUES during the callback: callers clear map's leading qword shortly after return.
    GameEventSpan virt_spans[256];
    uint32_t n_virt = 0;
    uint64_t virt_bytes = 0;
    for (uint32_t i = 0; i < v_count; ++i) {
        const GuestChunkEntry& e = entries[i];
        if (n_virt < 256 && e.bytes)
            virt_spans[n_virt++] = {e.placed_va, e.bytes};
        virt_bytes += e.bytes;
    }

    GameEventSpan phys_spans[256];
    uint32_t n_phys = 0;
    uint64_t phys_bytes = 0;
    for (uint32_t i = 0; i < p_count; ++i) {
        const GuestChunkEntry& e = entries[v_count + i];
        if (n_phys < 256 && e.bytes)
            phys_spans[n_phys++] = {e.placed_va, e.bytes};
        phys_bytes += e.bytes;
    }

    if (p_count)
        g_state.placed_calls_with_phys.fetch_add(1, std::memory_order_relaxed);
    if (v_count) {
        g_state.placed_virt_spans.fetch_add(v_count, std::memory_order_relaxed);
        g_state.placed_virt_bytes.fetch_add(virt_bytes, std::memory_order_relaxed);
    }
    if (p_count) {
        g_state.placed_phys_spans.fetch_add(p_count, std::memory_order_relaxed);
        g_state.placed_phys_bytes.fetch_add(phys_bytes, std::memory_order_relaxed);
    }
    g_state.placed_callers.record(return_pc, p_count, phys_bytes);

    auto fn_phys = n_phys ? g_state.sink_placed.load(std::memory_order_acquire) : nullptr;
    auto fn_virt = n_virt ? g_state.sink_virtual.load(std::memory_order_acquire) : nullptr;
    if (fn_phys || fn_virt) {
        const PlacedCallerClass cls = game_events_classify_placed_caller(return_pc);
        const uint64_t seq = host::gfx::memory::next_event_seq();
        void* ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
        if (fn_virt)
            fn_virt(ctx, virt_spans, n_virt, cls.family, return_pc, seq);
        const PostFixupKind hold_kind = fn_phys ? post_fixup_kind_for_return(return_pc) : PostFixupKind::None;
        if (hold_kind != PostFixupKind::None) {
            HeldPlaced& h = t_held_placed;
            h.n = n_phys;
            h.kind = hold_kind;
            h.caller_pc = return_pc;
            h.cls = cls;
            std::memcpy(h.spans, phys_spans, n_phys * sizeof phys_spans[0]);
            h.pending = true;
            g_state.map_data_held.fetch_add(1, std::memory_order_relaxed);
        } else if (fn_phys) {
            fn_phys(ctx, phys_spans, n_phys, cls.policy, cls.family, return_pc, seq);
        }
    }

    if (g_state.release_logs.pending())
        game_events_drain_logs();

    const bool trace_assets = game_events_asset_trace_enabled();
    const bool log_placed = ge::want_log(g_state.log_count_placed);
    if (__builtin_expect(trace_assets || log_placed, 0)) {
        const uint64_t now_us = ge::elapsed_us();
        if (trace_assets)
            ge::trace_placed_chunks_asset_matches(virt_spans, n_virt, phys_spans, n_phys, return_pc, v_count, p_count,
                                                  phys_bytes, now_us);
        if (log_placed) {
            char buf[256];
            const uint64_t first_va = n_phys ? phys_spans[0].cpu_va : 0;
            const uint64_t first_sz = n_phys ? phys_spans[0].bytes : 0;
            std::snprintf(buf, sizeof buf,
                          "[events] placed_chunks +%" PRIu64 "us ret=0x%" PRIx64 " V=%u P=%u phys_bytes=0x%" PRIx64
                          " first=(0x%" PRIx64 "+0x%" PRIx64 ")",
                          now_us, return_pc, v_count, p_count, phys_bytes, first_va, first_sz);
            game_event_log(buf);
        }
    }
}

__attribute__((ms_abi)) void host_ge_on_release_subpages(uint64_t cpu_va, uint64_t pages_4k,
                                                         uint64_t caller_pc) noexcept {
    // Runs under the guest page-pool lock: strictly lock-free, never waits on anything, never formats or logs.
    const uint64_t bytes = pages_4k << 12;
    g_state.release_calls.fetch_add(1, std::memory_order_relaxed);
    g_state.release_pages_4k.fetch_add(pages_4k, std::memory_order_relaxed);
    g_state.release_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_state.release_callers.record(caller_pc, pages_4k, bytes);

    if (bytes) {
        void* const ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
        if (auto fn = g_state.sink_retire.load(std::memory_order_acquire)) {
            const uint64_t seq = host::gfx::memory::next_event_seq();
            fn(ctx, cpu_va, bytes, seq);
        }
        if (auto obs = g_state.sink_observe_release_gpu.load(std::memory_order_acquire)) {
            const uint64_t gpu_va = ge::translate_arena_va_lockfree(cpu_va, ArenaVaDir::CpuToGpu, /*strict=*/true);
            obs(ctx, gpu_va, cpu_va, bytes, caller_pc);
        }
    }

    if (ge::want_release_log_lockfree())
        g_state.release_logs.push(caller_pc, cpu_va, pages_4k);
}

// stream.{map_data,map_types,meta_data}_post_fixup: each store's fixups have run; publish ONLY spans held by the
// matching store so a no-WritebackPhysical path (e.g. MetaDataStore's raw-file parser) can never flush another store's
// held spans.
__attribute__((ms_abi)) void host_ge_on_map_data_post_fixup() noexcept {
    publish_held_placed_for_kind(t_held_placed, PostFixupKind::MapData);
}

__attribute__((ms_abi)) void host_ge_on_map_types_post_fixup() noexcept {
    publish_held_placed_for_kind(t_held_placed, PostFixupKind::MapTypes);
}

__attribute__((ms_abi)) void host_ge_on_meta_data_post_fixup() noexcept {
    publish_held_placed_for_kind(t_held_placed, PostFixupKind::MetaData);
}

// stream.release_small_slab: a physical chunk below 0x801 bytes returns to its slab allocator, whose 4 KiB page
// stream.release_subpages sees only once the whole slab is free. Runs under the allocator's lock: lock-free only.
__attribute__((ms_abi)) void host_ge_on_release_small_slab(uint64_t cpu_va, uint64_t bytes) noexcept {
    if (!cpu_va || !bytes)
        return;
    g_state.small_slab_calls.fetch_add(1, std::memory_order_relaxed);
    g_state.small_slab_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (auto fn = g_state.sink_retire.load(std::memory_order_acquire))
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), cpu_va, bytes, host::gfx::memory::next_event_seq());
}

__attribute__((ms_abi)) void host_ge_on_mip_residency(const uint8_t* handle, const uint8_t* work,
                                                      const uint8_t* resource, const uint8_t* entry) noexcept {
    g_state.mip_calls.fetch_add(1, std::memory_order_relaxed);
    uint32_t layout_idx = 0;
    uint16_t table_idx = 0;
    uint64_t work_tag = 0;
    uint64_t work_old_backing = 0;
    uint64_t res_va = 0;
    uint64_t res_bytes = 0;
    uint8_t completed_rank = 0;
    uint8_t cap_rank = 0;

    if (handle) {
        uint32_t w0 = 0;
        std::memcpy(&w0, handle, 4);
        layout_idx = w0 & 0xfffu;
        std::memcpy(&table_idx, handle + 6, 2);
    }
    if (work) {
        std::memcpy(&work_tag, work, 8);
        std::memcpy(&work_old_backing, work + 8, 8);
    }
    if (resource) {
        // Exact size encoding from 0x14041dba1..dbb2:
        //   unit  = *(uint16_t*)(resource + 0xc) & 0xfff
        //   bytes = uint64_t(*(uint32_t*)(resource + 0x8)) * unit
        // Backing swaps in 0x1443c4bf0 write unit=0x400 (1 KiB) and count=bytes>>10, while
        // non-swapped (status-only) textures keep their original unit (e.g. 1 byte).
        uint32_t count = 0;
        uint16_t unit_word = 0;
        std::memcpy(&count, resource + 8, 4);
        std::memcpy(&unit_word, resource + 0xc, 2);
        std::memcpy(&res_va, resource + 0x18, 8);
        const uint64_t unit = unit_word & 0xfffu;
        res_bytes = uint64_t(count) * unit;
    }
    if (entry) {
        completed_rank = entry[0xc];
        cap_rank = entry[0xe];
    }

    if (work_old_backing) {
        g_state.mip_backing_swaps.fetch_add(1, std::memory_order_relaxed);
        g_state.mip_swap_bytes.fetch_add(res_bytes, std::memory_order_relaxed);
    } else {
        g_state.mip_status_only.fetch_add(1, std::memory_order_relaxed);
        g_state.mip_status_bytes.fetch_add(res_bytes, std::memory_order_relaxed);
    }
    g_state.mip_bytes.fetch_add(res_bytes, std::memory_order_relaxed);

    auto obs = g_state.sink_observe_mip_residency.load(std::memory_order_acquire);
    auto obs_tex = g_state.sink_observe_mip_residency_tex.load(std::memory_order_acquire);
    if (obs || obs_tex) {
        const uint64_t old_gpu_va =
            ge::translate_arena_va_lockfree(work_old_backing, ArenaVaDir::CpuToGpu, /*strict=*/false);
        const uint64_t res_gpu_va = ge::translate_arena_va_lockfree(res_va, ArenaVaDir::CpuToGpu, /*strict=*/false);
        void* const ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
        if (obs)
            obs(ctx, old_gpu_va, res_gpu_va, res_bytes, completed_rank, cap_rank);
        if (obs_tex)
            obs_tex(ctx, reinterpret_cast<uint64_t>(resource), reinterpret_cast<uint64_t>(handle), table_idx,
                    layout_idx, old_gpu_va, res_gpu_va, res_bytes, uint8_t(work_tag & 7u), uint8_t(work_tag >> 61),
                    completed_rank, cap_rank);
    }

    if (ge::want_log(g_state.log_count_mip)) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "[events] mip_residency layout=%u slot=%u rank=%u->%u completed=%u cap=%u res_va=0x%" PRIx64
                      " bytes=0x%" PRIx64 " old_va=0x%" PRIx64,
                      layout_idx, unsigned(table_idx), unsigned(work_tag & 7u), unsigned(work_tag >> 61),
                      unsigned(completed_rank), unsigned(cap_rank), res_va, res_bytes, work_old_backing);
        game_event_log(buf);
    }
}

__attribute__((ms_abi)) uint64_t host_ge_on_cpu_map_track(const uint8_t* rec, uint32_t ok, uint64_t return_pc,
                                                          uint64_t orig_rax) noexcept {
    if (!ok || !rec || !g_state.cpu_map_tracker.enabled.load(std::memory_order_relaxed))
        return orig_rax;
    // Exclude read-only maps (mode == 1) and Bink plane registration symmetrically with stream.cpu_map_unmap.
    if (rec[0x3c] == 1)
        return orig_rax;
    const uint64_t bink_lo = host_ge_cpu_map_track_bink_start;
    const uint64_t bink_hi = host_ge_cpu_map_track_bink_end;
    if (bink_lo && return_pc >= bink_lo && return_pc <= bink_hi)
        return orig_rax;
    uint64_t base_va = 0;
    std::memcpy(&base_va, rec + 0x00, 8);
    // Only streaming-arena mappings depend on stream.cpu_map_unmap for ArenaHeap commit publication; Slot 2 BAR1 VRAM,
    // Pool 0 HostHeap, and committed resources are directly GPU-visible and legitimately stay mapped across fast
    // present ticks (e.g. loading/pause at ~1000 FPS vs 20 Hz simulation ticks). Filter symmetrically with unmap.
    if (base_va && cpu_map_va_in_streaming_arena(base_va))
        g_state.cpu_map_tracker.on_map(base_va, return_pc);
    return orig_rax;
}

__attribute__((ms_abi)) void host_ge_on_sw_decode(uint64_t va, uint64_t bytes, uint64_t site_pc) noexcept {
    if (!va || !bytes)
        return;
    g_state.sw_decode_calls.fetch_add(1, std::memory_order_relaxed);
    g_state.sw_decode_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_state.sw_decode_callers.record(site_pc, 1, bytes);

    if (auto fn = g_state.sink_writeback.load(std::memory_order_acquire)) {
        const uint64_t seq = host::gfx::memory::next_event_seq();
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), va, bytes, site_pc, seq);
    }

    if (ge::want_log(g_state.log_count_sw_decode)) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "[events] sw_decode site=0x%" PRIx64 " va=0x%" PRIx64 " bytes=0x%" PRIx64,
                      site_pc, va, bytes);
        game_event_log(buf);
    }
}

__attribute__((ms_abi)) void host_ge_on_cpu_map_unmap(const uint8_t* rec, uint64_t return_pc) noexcept {
    if (!rec)
        return;
    // Exclude read-only unmaps (GfxCpuMapRecord::mode == 1).
    const uint8_t mode = rec[0x3c];
    if (mode == 1)
        return;
    // Exclude Bink plane-setup unmaps (Bink_RegisterTexturePlanes): Bink maps once, immediately unmaps, and
    // retains the pointers for later Bink2Scarlett.dll writes tracked separately by video_events.
    const uint64_t bink_lo = host_ge_cpu_map_unmap_bink_start;
    const uint64_t bink_hi = host_ge_cpu_map_unmap_bink_end;
    if (bink_lo && return_pc >= bink_lo && return_pc <= bink_hi)
        return;

    uint64_t base_va = 0;
    std::memcpy(&base_va, rec + 0x00, 8);
    if (!base_va)
        return;
    // Skip non-arena/non-Low4G mappings (Slot 2 BAR1 VRAM, Pool 0 HostHeap, committed resources): CPU writes go
    // directly to GPU-visible memory (or ID3D12Resource::Unmap for textures), so GpuMemory::publish_event_bytes is a
    // no-op. Streaming-arena and Low4G (Range E suffix) VAs pass through cleanly.
    if (!cpu_map_va_may_need_unmap_publish(base_va)) {
        g_state.cpu_map_unmap_non_arena_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    uint32_t mapped_size = 0;
    uint64_t written_begin = 0;
    uint64_t written_end = 0;
    std::memcpy(&mapped_size, rec + 0x18, 4);
    std::memcpy(&written_begin, rec + 0x20, 8);
    std::memcpy(&written_end, rec + 0x28, 8);
    // Checking-mode tracker: retire matching active non-RO streaming-arena mapping before any zero-byte or TLAS early
    // return.
    g_state.cpu_map_tracker.on_unmap(base_va);
    // Wave 2B opt-in: gfxBvh_FillGeometryDescs+0x468 leaves written_end == 0 on its TLAS instance buffer unmap
    // (otherwise full-fallbacking the entire ~862 KiB capacity). When skip_sw_bvh_rehydrate is ON, bvh_announce
    // publishes the exact num_descs * 64 bytes (for descs_layout == 0), so skip the written_end == 0 fallback here.
    if (written_end == 0 && g_skip_sw_bvh_rehydrate.load(std::memory_order_acquire) &&
        host_ge_cpu_map_unmap_bvh_tlas_return && return_pc == host_ge_cpu_map_unmap_bvh_tlas_return)
        return;

    uint64_t va = 0;
    uint64_t bytes = 0;
    bool zero_range_fallback = false;
    if (written_end > written_begin) {
        if (mapped_size > 0 && written_end > mapped_size) {
            static std::atomic<bool> logged_oob{false};
            if (!logged_oob.exchange(true, std::memory_order_relaxed)) {
                char buf[200];
                std::snprintf(buf, sizeof buf,
                              "[events] cpu_map_unmap written_end=0x%" PRIx64 " > mapped_size=0x%x (begin=0x%" PRIx64
                              " ret=0x%" PRIx64 "); falling back to full mapped span",
                              written_end, mapped_size, written_begin, return_pc);
                game_event_log(buf);
            }
            va = base_va;
            bytes = mapped_size;
        } else {
            if (base_va > UINT64_MAX - written_end)
                return;
            va = base_va + written_begin;
            bytes = written_end - written_begin;
        }
    } else if (written_end == 0) {
        va = base_va;
        bytes = mapped_size;
        zero_range_fallback = true;
    } else {
        return;
    }
    if (!bytes)
        return;

    g_state.cpu_map_unmap_calls.fetch_add(1, std::memory_order_relaxed);
    g_state.cpu_map_unmap_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (zero_range_fallback) {
        g_state.cpu_map_unmap_full_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        g_state.cpu_map_unmap_full_fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    g_state.cpu_map_unmap_callers.record(return_pc, 1, bytes, zero_range_fallback);

    if (auto fn = g_state.sink_writeback.load(std::memory_order_acquire)) {
        const uint64_t seq = host::gfx::memory::next_event_seq();
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), va, bytes, return_pc, seq);
    }

    if (ge::want_log(g_state.log_count_cpu_map_unmap)) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "[events] cpu_map_unmap ret=0x%" PRIx64 " va=0x%" PRIx64 " bytes=0x%" PRIx64 " mode=%u",
                      return_pc, va, bytes, unsigned(mode));
        game_event_log(buf);
    }
}

// stream.pool_free_provenance (sub_144f8f330 entry) and the empty-page unmap of memArena_FreeSubpage
// (memory.subpage_virtual_free): arena pages back in the page pool. Lock-free, never waits.
__attribute__((ms_abi)) void host_ge_on_pool_free(uint64_t cpu_va, uint64_t bytes) noexcept {
    g_state.pool_free_calls.fetch_add(1, std::memory_order_relaxed);
    g_state.pool_free_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (auto fn = g_state.sink_pool_free.load(std::memory_order_acquire))
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), cpu_va, bytes);
}

// stream.place_resource (memArena_PlaceResource 0x14014c7e5): registers every physical chunk in pgResourceMap.
// Runs under mem_page_pool_lock; strictly lock-free/leaf-mutex, never waits.
__attribute__((ms_abi)) void host_ge_on_place_resource(const uint8_t* map) noexcept {
    if (!map)
        return;
    auto fn = g_state.sink_place_arena_chunk.load(std::memory_order_acquire);
    if (!fn)
        return;
    void* const ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
    const uint32_t v_count = map[0];
    const uint32_t p_count = map[1];
    const auto* entries = reinterpret_cast<const GuestChunkEntry*>(map + 0x10);
    for (uint32_t i = 0; i < p_count; ++i) {
        const GuestChunkEntry& e = entries[v_count + i];
        if (e.placed_va && e.bytes)
            fn(ctx, e.placed_va, e.bytes);
    }
}

// memory.pool0_alloc (grcGpuHeap_AllocResourceMemoryPool0 0x1424746d0): routes Pool 0 to HostHeap.
__attribute__((ms_abi)) void* host_pool0_alloc(uint64_t size, uint64_t align) noexcept {
    auto fn = g_state.sink_pool0_alloc.load(std::memory_order_acquire);
    if (!fn)
        DIAG_STOP(host_stop, 134, "component=game_events text=\"memory.pool0_alloc called without HostHeap sink\"");
    return fn(g_state.sink_ctx.load(std::memory_order_relaxed), size, align);
}

// memory.pool0_free (grcGpuHeap_FreePool0 0x140bfae70): frees HostHeap pointers and forwards non-HostHeap pointers
// (e.g. M8 callers sysMemSimpleAllocator_Dtor 0x142219f30 and gfxPipelineRecords_ReleaseAll 0x142482c70) to stock.
__attribute__((ms_abi)) void host_pool0_free(void* ptr) noexcept {
    if (!ptr)
        return;
    if (auto fn = g_state.sink_pool0_free.load(std::memory_order_acquire)) {
        if (fn(g_state.sink_ctx.load(std::memory_order_relaxed), ptr))
            return;
    }
    const uint64_t get_pool_addr = g_state.pool0_get_pool.load(std::memory_order_acquire);
    const uint64_t free_vtable_addr = g_state.pool0_free_via_vtable.load(std::memory_order_acquire);
    if (!get_pool_addr || !free_vtable_addr)
        DIAG_STOP(host_stop, 134,
                  "component=game_events text=\"memory.pool0_free non-HostHeap pointer 0x%" PRIx64
                  " with unbound fallback\"",
                  reinterpret_cast<uint64_t>(ptr));
    using GetPoolFn = void*(__attribute__((ms_abi))*)(uint32_t, uint32_t);
    using FreeVtableFn = void(__attribute__((ms_abi))*)(void*, void*);
    void* alloc = reinterpret_cast<GetPoolFn>(get_pool_addr)(0, 0);
    reinterpret_cast<FreeVtableFn>(free_vtable_addr)(alloc, ptr);
}

// memory.allocator_free_check (sysMemAllocator_FreeViaVtable 0x140093420, checking mode only): M8 invariant guard
// asserting that the game's allocator never receives a HostHeap pointer.
__attribute__((ms_abi)) void host_allocator_free_check(void* alloc, void* ptr) noexcept {
    if (!ptr)
        return;
    if (auto fn = g_state.sink_host_heap_contains.load(std::memory_order_acquire)) {
        if (fn(g_state.sink_ctx.load(std::memory_order_relaxed), ptr))
            DIAG_STOP(host_stop, 134,
                      "component=game_events text=\"M8 violation: sysMemAllocator_FreeViaVtable received HostHeap "
                      "pointer 0x%" PRIx64 " (alloc=0x%" PRIx64 ")\"",
                      reinterpret_cast<uint64_t>(ptr), reinterpret_cast<uint64_t>(alloc));
    }
    auto* const* vtbl = *reinterpret_cast<void* const* const*>(alloc);
    using VFreeFn = void(__attribute__((ms_abi))*)(void*, void*);
    reinterpret_cast<VFreeFn>(vtbl[2])(alloc, ptr);
}

__attribute__((ms_abi)) void host_ge_on_free_mip_block(uint64_t gpu_va, uint32_t bytes) noexcept {
    if (auto free = g_state.sink_free_mip_block.load(std::memory_order_acquire))
        free(g_state.sink_ctx.load(std::memory_order_relaxed), gpu_va, bytes);
}

} // extern "C"

void* game_events_placed_chunks_entry() {
    return reinterpret_cast<void*>(&host_ge_placed_chunks_stub);
}
void* game_events_release_subpages_entry() {
    return reinterpret_cast<void*>(&host_ge_release_subpages_stub);
}
void* game_events_map_data_post_fixup_entry() {
    return reinterpret_cast<void*>(&host_ge_map_data_post_fixup_stub);
}
void* game_events_map_types_post_fixup_entry() {
    return reinterpret_cast<void*>(&host_ge_map_types_post_fixup_stub);
}
void* game_events_meta_data_post_fixup_entry() {
    return reinterpret_cast<void*>(&host_ge_meta_data_post_fixup_stub);
}
void* game_events_release_small_slab_entry() {
    return reinterpret_cast<void*>(&host_ge_release_small_slab_stub);
}
void* game_events_free_mip_block_entry() {
    return reinterpret_cast<void*>(&host_ge_free_mip_block_stub);
}
void* game_events_pool_free_entry() {
    return reinterpret_cast<void*>(&host_ge_pool_free_stub);
}
void* game_events_place_resource_entry() {
    return reinterpret_cast<void*>(&host_ge_place_resource_stub);
}
void* game_events_pool0_alloc_entry() {
    return reinterpret_cast<void*>(&host_pool0_alloc);
}
void* game_events_pool0_free_entry() {
    return reinterpret_cast<void*>(&host_pool0_free);
}
void* game_events_allocator_free_check_entry() {
    return reinterpret_cast<void*>(&host_allocator_free_check);
}
void* game_events_mip_residency_entry() {
    return reinterpret_cast<void*>(&host_ge_mip_residency_stub);
}
void* game_events_sw_decode_multi_entry() {
    return reinterpret_cast<void*>(&host_ge_sw_decode_multi_stub);
}
void* game_events_sw_decode_single_entry() {
    return reinterpret_cast<void*>(&host_ge_sw_decode_single_stub);
}
void* game_events_cpu_map_unmap_entry() {
    return reinterpret_cast<void*>(&host_ge_cpu_map_unmap_stub);
}
void* game_events_cpu_map_track_entry() {
    return reinterpret_cast<void*>(&host_ge_cpu_map_track_stub);
}

bool game_events_on_placed_chunks_applied(const PatchSite& p, std::string& err) {
    uint64_t cpu = 0, gpu = 0;
    if (!p.target("cpu_base", cpu, err) || !p.target("gpu_base", gpu, err))
        return false;
    host_ge_placed_cpu_base_ptr = reinterpret_cast<const uint64_t*>(cpu);
    host_ge_placed_gpu_base_ptr = reinterpret_cast<const uint64_t*>(gpu);
    g_cpu_map_arena_cpu_base_ptr.store(host_ge_placed_cpu_base_ptr, std::memory_order_release);
    g_cpu_map_arena_gpu_base_ptr.store(host_ge_placed_gpu_base_ptr, std::memory_order_release);
    host_ge_placed_resume = p.resume;
    const size_t caller_count = ge::placed_caller_count();
    if (const size_t held = game_events_bind_placed_callers(p.image_base); held != caller_count) {
        char line[160];
        std::snprintf(line, sizeof line,
                      "[game-events] stream.placed_chunks: %zu of %zu measured callers not at their bytes; they stay "
                      "tracked",
                      caller_count - held, caller_count);
        game_event_log(line);
    }
    (void)ge::event_log_limit();
    (void)game_events_asset_trace_enabled();
    g_state.placed_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_release_subpages_applied(const PatchSite& p, std::string& err) {
    if (!p.target("helper", host_ge_release_helper, err))
        return false;
    host_ge_release_resume = p.resume;
    (void)ge::event_log_limit();
    g_state.release_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_map_data_post_fixup_applied(const PatchSite& p, std::string& err) {
    uint64_t placed_return = 0;
    if (!p.target("placed_return", placed_return, err))
        return false;
    host_ge_map_data_resume = p.resume;
    g_map_data_placed_return = placed_return; // after the resume: a held span always has its flush site
    g_state.map_data_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_map_types_post_fixup_applied(const PatchSite& p, std::string& err) {
    uint64_t placed_return = 0;
    if (!p.target("placed_return", placed_return, err))
        return false;
    host_ge_map_types_resume = p.resume;
    g_map_types_placed_return = placed_return; // after the resume: a held span always has its flush site
    g_state.map_types_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_meta_data_post_fixup_applied(const PatchSite& p, std::string& err) {
    uint64_t placed_return = 0;
    if (!p.target("placed_return", placed_return, err))
        return false;
    host_ge_meta_data_resume = p.resume;
    g_meta_data_placed_return = placed_return; // after the resume: a held span always has its flush site
    g_state.meta_data_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_release_small_slab_applied(const PatchSite& p, std::string&) {
    host_ge_small_slab_resume = p.resume;
    g_state.small_slab_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_pool_free_applied(const PatchSite& p, std::string& err) {
    uint64_t cpu = 0;
    if (!p.target("cpu_base", cpu, err))
        return false;
    host_ge_pool_free_cpu_base_ptr = reinterpret_cast<const uint64_t*>(cpu);
    host_ge_pool_free_resume = p.resume;
    return true;
}

void game_events_bind_pool_free_for_test(uint64_t resume, const uint64_t* cpu_base_ptr) {
    host_ge_pool_free_cpu_base_ptr = cpu_base_ptr;
    host_ge_pool_free_resume = resume;
}

bool game_events_on_place_resource_applied(const PatchSite& p, std::string& err) {
    uint64_t used = 0, peak = 0;
    if (!p.target("used", used, err) || !p.target("peak", peak, err))
        return false;
    host_ge_place_resource_used_ptr = reinterpret_cast<const uint64_t*>(used);
    host_ge_place_resource_peak_ptr = reinterpret_cast<const uint64_t*>(peak);
    host_ge_place_resource_resume = p.resume;
    return true;
}

void game_events_bind_place_resource_for_test(uint64_t resume, const uint64_t* used_ptr, const uint64_t* peak_ptr) {
    host_ge_place_resource_used_ptr = used_ptr;
    host_ge_place_resource_peak_ptr = peak_ptr;
    host_ge_place_resource_resume = resume;
}

bool game_events_on_pool0_alloc_applied(const PatchSite&, std::string&) {
    return true;
}

bool game_events_on_pool0_free_applied(const PatchSite& p, std::string& err) {
    uint64_t get_pool = 0;
    uint64_t free_via_vtable = 0;
    if (!p.target("get_pool", get_pool, err) || !p.target("free_via_vtable", free_via_vtable, err))
        return false;
    g_state.pool0_get_pool.store(get_pool, std::memory_order_release);
    g_state.pool0_free_via_vtable.store(free_via_vtable, std::memory_order_release);
    return true;
}

void game_events_bind_pool0_free_for_test(uint64_t get_pool, uint64_t free_via_vtable) {
    g_state.pool0_get_pool.store(get_pool, std::memory_order_release);
    g_state.pool0_free_via_vtable.store(free_via_vtable, std::memory_order_release);
}

bool game_events_on_allocator_free_check_applied(const PatchSite&, std::string&) {
    return true;
}

bool game_events_on_free_mip_block_applied(const PatchSite& p, std::string&) {
    host_ge_free_mip_resume = p.resume;
    return true;
}

bool game_events_on_mip_residency_applied(const PatchSite& p, std::string&) {
    host_ge_mip_resume = p.resume;
    (void)ge::event_log_limit();
    g_state.mip_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_sw_decode_multi_applied(const PatchSite& p, std::string& err) {
    if (!p.target("callee", host_ge_sw_decode_multi_callee, err))
        return false;
    host_ge_sw_decode_multi_site = p.site;
    (void)ge::event_log_limit();
    g_state.sw_decode_multi_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_sw_decode_single_applied(const PatchSite& p, std::string& err) {
    if (!p.target("callee", host_ge_sw_decode_single_callee, err))
        return false;
    host_ge_sw_decode_single_site = p.site;
    (void)ge::event_log_limit();
    g_state.sw_decode_single_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_cpu_map_unmap_applied(const PatchSite& p, std::string& err) {
    if (!p.target("bink_reg_start", host_ge_cpu_map_unmap_bink_start, err) ||
        !p.target("bink_reg_end", host_ge_cpu_map_unmap_bink_end, err) ||
        !p.target("bvh_tlas_unmap_return", host_ge_cpu_map_unmap_bvh_tlas_return, err))
        return false;
    host_ge_cpu_map_unmap_resume = p.resume;
    (void)ge::event_log_limit();
    g_state.cpu_map_unmap_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_cpu_map_track_applied(const PatchSite& p, std::string& err) {
    if (!p.target("bink_reg_start", host_ge_cpu_map_track_bink_start, err) ||
        !p.target("bink_reg_end", host_ge_cpu_map_track_bink_end, err))
        return false;
    g_state.cpu_map_track_applied.store(true, std::memory_order_release);
    g_state.cpu_map_tracker.enabled.store(g_checking_mode.load(std::memory_order_acquire), std::memory_order_release);
    return true;
}

void game_events_bind_cpu_map_arena_size(const uint64_t* arena_size_ptr) noexcept {
    g_cpu_map_arena_size_ptr.store(arena_size_ptr, std::memory_order_release);
}

void game_events_bind_placed_chunks_for_test(uint64_t resume, const uint64_t* cpu_base_ptr,
                                             const uint64_t* gpu_base_ptr) {
    host_ge_placed_cpu_base_ptr = cpu_base_ptr;
    host_ge_placed_gpu_base_ptr = gpu_base_ptr;
    host_ge_placed_resume = resume;
    g_state.placed_applied.store(true, std::memory_order_release);
}

void game_events_bind_release_subpages_for_test(uint64_t resume, uint64_t helper_addr) {
    host_ge_release_helper = helper_addr;
    host_ge_release_resume = resume;
    (void)ge::event_log_limit();
    g_state.release_applied.store(true, std::memory_order_release);
}

void game_events_bind_map_data_post_fixup_for_test(uint64_t resume, uint64_t placed_return) {
    host_ge_map_data_resume = resume;
    g_map_data_placed_return = placed_return;
    g_state.map_data_applied.store(placed_return != 0, std::memory_order_release);
}

void game_events_bind_map_types_post_fixup_for_test(uint64_t resume, uint64_t placed_return) {
    host_ge_map_types_resume = resume;
    g_map_types_placed_return = placed_return;
    g_state.map_types_applied.store(placed_return != 0, std::memory_order_release);
}

void game_events_bind_meta_data_post_fixup_for_test(uint64_t resume, uint64_t placed_return) {
    host_ge_meta_data_resume = resume;
    g_meta_data_placed_return = placed_return;
    g_state.meta_data_applied.store(placed_return != 0, std::memory_order_release);
}

void game_events_bind_release_small_slab_for_test(uint64_t resume) {
    host_ge_small_slab_resume = resume;
    g_state.small_slab_applied.store(true, std::memory_order_release);
}

void game_events_bind_mip_residency_for_test(uint64_t resume) {
    host_ge_mip_resume = resume;
    g_state.mip_applied.store(true, std::memory_order_release);
}

void game_events_bind_sw_decode_for_test(uint64_t multi_callee, uint64_t multi_site, uint64_t single_callee,
                                         uint64_t single_site) {
    host_ge_sw_decode_multi_callee = multi_callee;
    host_ge_sw_decode_multi_site = multi_site;
    host_ge_sw_decode_single_callee = single_callee;
    host_ge_sw_decode_single_site = single_site;
    g_state.sw_decode_multi_applied.store(true, std::memory_order_release);
    g_state.sw_decode_single_applied.store(true, std::memory_order_release);
}

void game_events_bind_cpu_map_unmap_for_test(uint64_t resume, uint64_t bink_start, uint64_t bink_end,
                                             uint64_t bvh_tlas_return) {
    host_ge_cpu_map_unmap_resume = resume;
    host_ge_cpu_map_unmap_bink_start = bink_start;
    host_ge_cpu_map_unmap_bink_end = bink_end;
    host_ge_cpu_map_unmap_bvh_tlas_return = bvh_tlas_return;
    g_state.cpu_map_unmap_applied.store(true, std::memory_order_release);
}

void game_events_bind_cpu_map_track_for_test(uint64_t bink_start, uint64_t bink_end) {
    host_ge_cpu_map_track_bink_start = bink_start;
    host_ge_cpu_map_track_bink_end = bink_end;
    g_state.cpu_map_track_applied.store(true, std::memory_order_release);
    g_state.cpu_map_tracker.enabled.store(g_checking_mode.load(std::memory_order_acquire), std::memory_order_release);
}

void game_events_bind_cpu_map_arena_bounds_for_test(const uint64_t* cpu_base_ptr, const uint64_t* gpu_base_ptr,
                                                    const uint64_t* arena_size_ptr) noexcept {
    g_cpu_map_arena_cpu_base_ptr.store(cpu_base_ptr, std::memory_order_release);
    g_cpu_map_arena_gpu_base_ptr.store(gpu_base_ptr, std::memory_order_release);
    g_cpu_map_arena_size_ptr.store(arena_size_ptr, std::memory_order_release);
}

} // namespace host::app
