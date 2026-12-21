// FrameArena, explicit-writeback, Range E/D, Sub390, and subpage-virtual hooks (game_events.h).

#include "game_events_internal.h"
#include "gfx/memory/game_budgets.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::app {

namespace ge {
// Direct Live ReBAR Range E GPU-RO suffix standalone WB buffer state (memory.range_e_suffix_{redirect,offset}).
std::atomic<uint64_t> g_direct_suffix_wb_va{0};
std::atomic<uint64_t> g_direct_suffix_wb_size{0};
} // namespace ge

using ge::ArenaVaDir;
using ge::CallerTable;
using ge::g_direct_suffix_wb_size;
using ge::g_direct_suffix_wb_va;
using ge::g_state;

namespace {

std::atomic<uint64_t> g_direct_suffix_c_off{0};
const uint64_t* g_range_e_suffix_range_c_base_ptr = nullptr;

using BindTransientCbvFn = void(__attribute__((ms_abi)) *)(uint64_t ctx, uint64_t slot, uint64_t range_c_base,
                                                           uint32_t offset, uint64_t size);
const uint64_t* g_range_e_suffix_bind_cbv_gfx_rc_base_ptr = nullptr;
const uint64_t* g_range_e_suffix_bind_cbv_cmp_rc_base_ptr = nullptr;
BindTransientCbvFn g_range_e_suffix_bind_cbv_gfx_callee = nullptr;
BindTransientCbvFn g_range_e_suffix_bind_cbv_cmp_callee = nullptr;

inline uint64_t range_e_suffix_offset_from(uint64_t ptr, uint64_t range_c_base) noexcept {
    const uint64_t wb = g_direct_suffix_wb_va.load(std::memory_order_acquire);
    const uint64_t sz = g_direct_suffix_wb_size.load(std::memory_order_relaxed);
    if (__builtin_expect(wb && (ptr - wb) < sz, 0))
        return (ptr - wb) + g_direct_suffix_c_off.load(std::memory_order_relaxed);
    return ptr - range_c_base;
}

// Per-thread lock-free writeback accumulator: avoids 5 cross-core shared atomic fetch_adds per call (~110k calls/s
// across 16 cores) while staying 100% exact on game_events_stats() / game_events_reset() and safe during teardown.
struct WritebackTls {
    static constexpr size_t kSlots = 32;
    struct Slot {
        std::atomic<uint64_t> pc{0};
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> bytes{0};
    };
    alignas(64) std::atomic<uint64_t> gen{0};
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> zero_size{0};
    std::atomic<uint64_t> bytes{0};
    Slot slots[kSlots];
    bool registered = false;

    void clear_for_gen(uint64_t g) noexcept {
        calls.store(0, std::memory_order_relaxed);
        zero_size.store(0, std::memory_order_relaxed);
        bytes.store(0, std::memory_order_relaxed);
        for (Slot& s : slots) {
            s.pc.store(0, std::memory_order_relaxed);
            s.calls.store(0, std::memory_order_relaxed);
            s.bytes.store(0, std::memory_order_relaxed);
        }
        gen.store(g, std::memory_order_release);
    }

    ~WritebackTls() noexcept;
};

struct WritebackTlsRegistry {
    std::mutex mu;
    std::atomic<uint64_t> reset_gen{1};
    std::vector<WritebackTls*> live;
};

WritebackTlsRegistry& writeback_tls_registry() noexcept {
    static auto* reg = new WritebackTlsRegistry();
    return *reg;
}

__attribute__((noinline)) WritebackTls* init_writeback_tls(WritebackTls& tls) noexcept {
    WritebackTlsRegistry& reg = writeback_tls_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (!tls.registered) {
        tls.clear_for_gen(reg.reset_gen.load(std::memory_order_acquire));
        reg.live.push_back(&tls);
        tls.registered = true;
    } else {
        tls.clear_for_gen(reg.reset_gen.load(std::memory_order_acquire));
    }
    return &tls;
}

WritebackTls::~WritebackTls() noexcept {
    if (!registered)
        return;
    WritebackTlsRegistry& reg = writeback_tls_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const uint64_t cur_gen = reg.reset_gen.load(std::memory_order_acquire);
    if (gen.load(std::memory_order_relaxed) == cur_gen) {
        const uint64_t c = calls.load(std::memory_order_relaxed);
        const uint64_t z = zero_size.load(std::memory_order_relaxed);
        const uint64_t b = bytes.load(std::memory_order_relaxed);
        if (c)
            g_state.writeback_calls.fetch_add(c, std::memory_order_relaxed);
        if (z)
            g_state.writeback_zero_size.fetch_add(z, std::memory_order_relaxed);
        if (b)
            g_state.writeback_bytes.fetch_add(b, std::memory_order_relaxed);
        for (const Slot& s : slots) {
            const uint64_t k = s.pc.load(std::memory_order_relaxed);
            const uint64_t sc = s.calls.load(std::memory_order_relaxed);
            if (k && sc) {
                const uint64_t sb = s.bytes.load(std::memory_order_relaxed);
                // Preserve exact per-caller counts by folding into CallerTable.
                const uint64_t pc = (k == 1ull) ? 0ull : k;
                g_state.writeback_callers.record(pc, sc, sb);
                if (sc > 1) {
                    // CallerTable::record added 1 to `calls` and `sc` to `spans`; adjust calls delta directly.
                    const uint64_t key_ct = pc ? pc : 1ull;
                    const size_t idx_ct = (key_ct * 0x9e3779b97f4a7c15ull) >> 56;
                    bool found = false;
                    for (size_t p = 0; p < CallerTable::kSlots; ++p) {
                        CallerTable::Slot& cs =
                            g_state.writeback_callers.slots[(idx_ct + p) & (CallerTable::kSlots - 1)];
                        if (cs.pc.load(std::memory_order_acquire) == key_ct) {
                            cs.calls.fetch_add(sc - 1u, std::memory_order_relaxed);
                            found = true;
                            break;
                        }
                    }
                    if (!found)
                        g_state.writeback_callers.overflow_calls.fetch_add(sc - 1u, std::memory_order_relaxed);
                }
            }
        }
    }
    auto it = std::find(reg.live.begin(), reg.live.end(), this);
    if (it != reg.live.end()) {
        *it = reg.live.back();
        reg.live.pop_back();
    }
    registered = false;
}

} // namespace

namespace ge {

void writeback_tls_reset_stats() noexcept {
    WritebackTlsRegistry& reg = writeback_tls_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.reset_gen.fetch_add(1, std::memory_order_release);
    g_state.writeback_calls.store(0, std::memory_order_relaxed);
    g_state.writeback_zero_size.store(0, std::memory_order_relaxed);
    g_state.writeback_bytes.store(0, std::memory_order_relaxed);
    g_state.writeback_callers.reset();
}

void writeback_tls_merge_stats(GameEventStats& s) {
    WritebackTlsRegistry& reg = writeback_tls_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const uint64_t cur_gen = reg.reset_gen.load(std::memory_order_acquire);
    for (const WritebackTls* tls : reg.live) {
        if (!tls || tls->gen.load(std::memory_order_acquire) != cur_gen)
            continue;
        s.writeback_calls += tls->calls.load(std::memory_order_relaxed);
        s.writeback_zero_size += tls->zero_size.load(std::memory_order_relaxed);
        s.writeback_bytes += tls->bytes.load(std::memory_order_relaxed);
        for (const WritebackTls::Slot& sl : tls->slots) {
            const uint64_t k = sl.pc.load(std::memory_order_acquire);
            const uint64_t c = sl.calls.load(std::memory_order_relaxed);
            if (!k || !c)
                continue;
            const uint64_t pc = (k == 1ull) ? 0ull : k;
            const uint64_t b = sl.bytes.load(std::memory_order_relaxed);
            bool merged = false;
            for (GameEventCallerStat& e : s.writeback_callers) {
                if (e.pc == pc) {
                    e.calls += c;
                    e.spans += c;
                    e.bytes += b;
                    merged = true;
                    break;
                }
            }
            if (!merged)
                s.writeback_callers.push_back({pc, c, c, b, 0, 0});
        }
    }
    std::sort(s.writeback_callers.begin(), s.writeback_callers.end(),
              [](const GameEventCallerStat& a, const GameEventCallerStat& b) {
                  if (a.calls != b.calls)
                      return a.calls > b.calls;
                  return a.bytes > b.bytes;
              });
}

void reset_direct_suffix_state() noexcept {
    g_direct_suffix_wb_va.store(0, std::memory_order_release);
    g_direct_suffix_wb_size.store(0, std::memory_order_release);
    g_direct_suffix_c_off.store(0, std::memory_order_release);
}

} // namespace ge

extern "C" {

uint64_t host_ge_writeback_resume = 0;

const uint64_t* host_ge_range_e_p2_ptr = nullptr;
const uint64_t* host_ge_range_e_base_ptr = nullptr;
bool host_ge_range_e_p2_has_full_rings = false;

const uint64_t* host_ge_range_de_pool_rings_ptr = nullptr;
const uint32_t* host_ge_range_de_pool_sizes_ptr = nullptr;
const uint32_t* host_ge_range_de_pool_counts_ptr = nullptr;
const uint8_t* host_ge_range_de_pool_indices_ptr = nullptr;
uint64_t* host_ge_range_de_pool5_base_ptr = nullptr;

const uint32_t* host_ge_sub390_mesh_bank_ptr = nullptr;
const uint64_t* host_ge_sub390_vb_bytes_ptr = nullptr;
const uint64_t* host_ge_sub390_vb_base_ptr = nullptr;
const uint64_t* host_ge_sub390_ib_bytes_ptr = nullptr;
const uint64_t* host_ge_sub390_ib_base_ptr = nullptr;
uint32_t* host_ge_sub390_ib_cursor_ptr = nullptr;

uint64_t host_ge_sub390_commit_resume = 0;
uint64_t host_ge_sub390_commit_site = 0;
const uint8_t* host_ge_sub390_commit_registry_ptr = nullptr;
const uint8_t* const* host_ge_sub390_commit_pool3_buf_ptr = nullptr;
const uint64_t* host_ge_sub390_commit_vb_base_ptr = nullptr;
const uint64_t* host_ge_sub390_commit_ib_base_ptr = nullptr;
const uint8_t* const* host_ge_sub390_commit_srv_pool_buf_ptr = nullptr;
const uint8_t* const* host_ge_sub390_commit_blob500_buf_ptr = nullptr;
__attribute__((ms_abi)) uint32_t host_orig_sub390_commit(uint8_t* owner) noexcept;

const uint64_t* host_ge_sub390_boot_base_ptr = nullptr;
const uint64_t* host_ge_sub390_boot_size_ptr = nullptr;
const uint8_t* host_ge_sub390_boot_registry_ptr = nullptr;
uint64_t host_ge_sub390_boot_site = 0;

uint64_t host_ge_range_e_suffix_redirect_resume = 0;

uint64_t host_mem_subpage_alloc_enter_resume = 0;
uint64_t host_mem_subpage_alloc_op_resume = 0;
uint64_t host_mem_subpage_find_pt_addr = 0;
uint64_t host_mem_subpage_find_head = 0;
uint64_t host_mem_subpage_find_unlinked = 0;
uint64_t host_mem_subpage_find_not_found = 0;
uint64_t host_mem_subpage_free_pt_addr = 0;
uint64_t host_mem_subpage_free_op_resume = 0;

void host_ge_explicit_writeback_stub();
void host_ge_range_e_layout_stub();
void host_ge_range_e_suffix_redirect_stub();
void host_ge_range_de_rotate_check_stub();
void host_ge_sub390_retire_check_stub();
void host_ge_sub390_boot_publish_stub();
void host_mem_subpage_alloc_enter_stub();
void host_mem_subpage_alloc_op_stub();
void host_mem_subpage_find_virtual_stub();
void host_mem_subpage_free_op_stub();

__attribute__((ms_abi)) void host_ge_on_explicit_writeback(uint64_t va, uint64_t bytes, uint64_t return_pc) noexcept {
    thread_local WritebackTls tls{};
    const uint64_t cur_gen = writeback_tls_registry().reset_gen.load(std::memory_order_relaxed);
    if (__builtin_expect(!tls.registered || tls.gen.load(std::memory_order_relaxed) != cur_gen, 0))
        init_writeback_tls(tls);
    // Single-writer relaxed load+store compiles to non-locked add on x86-64 (zero bus lock / cross-core bounce).
    tls.calls.store(tls.calls.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    if (!bytes)
        tls.zero_size.store(tls.zero_size.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    tls.bytes.store(tls.bytes.load(std::memory_order_relaxed) + bytes, std::memory_order_relaxed);

    const uint64_t key = return_pc ? return_pc : 1ull;
    const size_t idx = (key * 0x9e3779b97f4a7c15ull) >> 59; // top 5 bits for 32 slots
    bool recorded = false;
    for (size_t probe = 0; probe < WritebackTls::kSlots; ++probe) {
        WritebackTls::Slot& s = tls.slots[(idx + probe) & (WritebackTls::kSlots - 1)];
        const uint64_t cur = s.pc.load(std::memory_order_relaxed);
        if (cur == key) {
            s.calls.store(s.calls.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
            s.bytes.store(s.bytes.load(std::memory_order_relaxed) + bytes, std::memory_order_relaxed);
            recorded = true;
            break;
        }
        if (cur == 0) {
            s.calls.store(1u, std::memory_order_relaxed);
            s.bytes.store(bytes, std::memory_order_relaxed);
            s.pc.store(key, std::memory_order_release);
            recorded = true;
            break;
        }
    }
    if (__builtin_expect(!recorded, 0))
        g_state.writeback_callers.record(return_pc, 1, bytes);

    if (bytes) {
        if (auto fn = g_state.sink_writeback.load(std::memory_order_acquire)) {
            const uint64_t seq = __builtin_expect(g_state.sink_writeback_needs_seq.load(std::memory_order_relaxed), 0)
                                     ? host::gfx::memory::next_event_seq()
                                     : 0ull;
            fn(g_state.sink_ctx.load(std::memory_order_relaxed), va, bytes, return_pc, seq);
        }
    }

    if (ge::want_log(g_state.log_count_writeback)) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "[events] explicit_writeback ret=0x%" PRIx64 " va=0x%" PRIx64 " bytes=0x%" PRIx64, return_pc, va,
                      bytes);
        game_event_log(buf);
    }
}

static void register_range_de_check_rings_if_bound() noexcept {
    auto reg_fn = g_state.sink_observe_frame_arena_check_ring.load(std::memory_order_acquire);
    if (!reg_fn || !host_ge_range_de_pool_rings_ptr || !host_ge_range_de_pool_sizes_ptr ||
        !host_ge_range_de_pool_counts_ptr)
        return;
    void* ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
    // Pools 1..5 live inside FrameArena Ranges D & E; Pool 0 is an external CPU-only allocation via
    // strStreamingRequest_InitExternalAllocation (0x140cc8260, read) outside FrameArena and is skipped cleanly.
    for (uint32_t p = 1u; p <= 5u; ++p) {
        const uint32_t count = host_ge_range_de_pool_counts_ptr[p];
        const uint64_t stride = host_ge_range_de_pool_sizes_ptr[p];
        const uint64_t* row = host_ge_range_de_pool_rings_ptr + size_t(p) * 3u;
        const uint64_t base = row[0];
        if (!base || !stride || count == 0u || count > 3u)
            continue;
        bool uniform = true;
        for (uint32_t s = 1u; s < count; ++s) {
            if (row[s] != base + uint64_t(s) * stride) {
                uniform = false;
                break;
            }
        }
        if (!uniform)
            continue;
        const auto id = static_cast<host::gfx::memory::FrameArenaCheckRingId>(p - 1u);
        reg_fn(ctx, id, base, stride, count);
    }
}

__attribute__((ms_abi)) void host_ge_on_range_e_layout() noexcept {
    if (!host_ge_range_e_p2_ptr || !host_ge_range_e_base_ptr)
        return;
    const uint64_t e_base = *host_ge_range_e_base_ptr;
    const uint64_t p2_ring0 = *host_ge_range_e_p2_ptr;
    // Align down to 4 KiB subpage boundary (Pool 2 starts at 0x87900000, 1 MiB aligned in stock builds).
    const uint64_t suffix_va = p2_ring0 & ~0xFFFull;
    const uint64_t direct_wb = g_direct_suffix_wb_va.load(std::memory_order_acquire);
    if (suffix_va && (suffix_va >= e_base || (direct_wb && suffix_va == direct_wb))) {
        // grcGpuHeap_LayoutRangesDE (0x140cc8170, read) lays out Pool 2 (row 2: 0x1477ae200, 3 slots) and Pool 3
        // (row 3: 0x1477ae218, 3 slots), both rotated per frame by sub_1426784b0 (read) and flushed by sub_142678250
        // (read). Validate uniform positive strides before advertising them as wait-free.
        host::gfx::memory::Tier3SuffixRing rings[2]{};
        size_t ring_count = 0;
        if (host_ge_range_e_p2_has_full_rings) {
            auto try_add_ring3 = [&](const uint64_t* r) noexcept {
                if (r[0] >= suffix_va && r[1] > r[0] && r[2] > r[1] && (r[2] - r[1]) == (r[1] - r[0]))
                    rings[ring_count++] = {r[0], r[1] - r[0], 3u};
            };
            try_add_ring3(host_ge_range_e_p2_ptr);
            try_add_ring3(host_ge_range_e_p2_ptr + 3);
        }
        if (auto fn = g_state.sink_observe_range_e_layout.load(std::memory_order_acquire))
            fn(g_state.sink_ctx.load(std::memory_order_relaxed), suffix_va, rings, ring_count);
    }
    register_range_de_check_rings_if_bound();
}

__attribute__((ms_abi)) void host_ge_on_range_de_rotate_check(uint64_t caller_pc) noexcept {
    register_range_de_check_rings_if_bound();
    auto rot_fn = g_state.sink_observe_frame_arena_ring_rotate.load(std::memory_order_acquire);
    if (!rot_fn || !host_ge_range_de_pool_indices_ptr || !host_ge_range_de_pool_counts_ptr)
        return;
    void* ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
    // Skip Pool 0 (external CPU-only allocation outside FrameArena); check incoming slots for Pools 1..5.
    for (uint32_t p = 1u; p <= 5u; ++p) {
        const uint32_t count = host_ge_range_de_pool_counts_ptr[p];
        const uint32_t incoming_slot = host_ge_range_de_pool_indices_ptr[p];
        if (count == 0u || count > 3u || incoming_slot >= count)
            continue;
        rot_fn(ctx, static_cast<host::gfx::memory::FrameArenaCheckRingId>(p - 1u), incoming_slot, caller_pc);
    }
}

__attribute__((ms_abi)) void host_ge_on_sub390_retire_check(uint64_t caller_pc) noexcept {
    auto reg_fn = g_state.sink_observe_frame_arena_check_ring.load(std::memory_order_acquire);
    auto rot_fn = g_state.sink_observe_frame_arena_ring_rotate.load(std::memory_order_acquire);
    if ((!reg_fn && !rot_fn) || !host_ge_sub390_mesh_bank_ptr || !host_ge_sub390_vb_bytes_ptr ||
        !host_ge_sub390_vb_base_ptr || !host_ge_sub390_ib_bytes_ptr || !host_ge_sub390_ib_base_ptr)
        return;
    void* ctx = g_state.sink_ctx.load(std::memory_order_relaxed);
    const uint32_t new_bank = *host_ge_sub390_mesh_bank_ptr & 1u;
    const uint64_t vb_bytes = *host_ge_sub390_vb_bytes_ptr;
    const uint64_t vb_cur = *host_ge_sub390_vb_base_ptr;
    if (vb_bytes > 0u && vb_cur > uint64_t(new_bank) * vb_bytes) {
        const uint64_t vb_ring0 = vb_cur - uint64_t(new_bank) * vb_bytes;
        if (reg_fn)
            reg_fn(ctx, host::gfx::memory::FrameArenaCheckRingId::Sub390MeshVb, vb_ring0, vb_bytes, 2u);
        if (rot_fn)
            rot_fn(ctx, host::gfx::memory::FrameArenaCheckRingId::Sub390MeshVb, new_bank, caller_pc);
    }
    const uint64_t ib_bytes = *host_ge_sub390_ib_bytes_ptr;
    const uint64_t ib_cur = *host_ge_sub390_ib_base_ptr;
    if (ib_bytes > 0u && ib_cur > uint64_t(new_bank) * ib_bytes) {
        const uint64_t ib_ring0 = ib_cur - uint64_t(new_bank) * ib_bytes;
        if (reg_fn)
            reg_fn(ctx, host::gfx::memory::FrameArenaCheckRingId::Sub390MeshIb, ib_ring0, ib_bytes, 2u);
        if (rot_fn)
            rot_fn(ctx, host::gfx::memory::FrameArenaCheckRingId::Sub390MeshIb, new_bank, caller_pc);
    }
}

// Consolidated MS-ABI C++ prologue wrapper for gfxSub390_CommitIndexRecord (0x144f3f640):
//  - Clean fast path (state >= 0): returns low 22-bit slot index immediately without touching the trampoline.
//  - Dirty path (state < 0): pre-snapshots dirty elements (`*(u8*)(elem+0x18) & 2`) and auxiliary pool dirty state
//    (Pool 3, Pool 10 bitmask, Pool 18), invokes stock gfxSub390_CommitIndexRecord, collects all committed primary
//    and auxiliary (Pools 3, 6 IB/VB, 10, 18) spans, and flushes them in a single batched lock-free call to
//    GpuMemory::commit_frame_arena_spans_lockfree.
__attribute__((ms_abi)) uint32_t host_ge_sub390_commit(uint8_t* owner) noexcept {
    if (__builtin_expect(!owner, 0))
        return 0u;
    int64_t state = 0;
    std::memcpy(&state, owner + 0x10, sizeof state);
    if (__builtin_expect(state >= 0, 1))
        return static_cast<uint32_t>(state) & 0x3fffffu;

    struct DirtyElemSnap {
        const uint8_t* elem = nullptr;
        uint32_t pool_idx = 0;
        bool p3_dirty = false;
        bool p18_dirty = false;
        uint64_t p10_dirty_mask = 0;
    };
    constexpr size_t kStackSnapCap = 32u;
    DirtyElemSnap stack_snaps[kStackSnapCap];
    std::vector<DirtyElemSnap> heap_snaps;
    size_t snap_count = 0;

    auto push_snap = [&](const DirtyElemSnap& s) noexcept {
        if (__builtin_expect(heap_snaps.empty() && snap_count < kStackSnapCap, 1)) {
            stack_snaps[snap_count++] = s;
        } else {
            if (heap_snaps.empty()) {
                heap_snaps.reserve(kStackSnapCap * 2u);
                heap_snaps.assign(stack_snaps, stack_snaps + snap_count);
            }
            heap_snaps.push_back(s);
            ++snap_count;
        }
    };

    uint32_t elem_count = 0;
    const uint8_t* const* elems = nullptr;
    std::memcpy(&elem_count, owner + 0x04, sizeof elem_count);
    std::memcpy(&elems, owner + 0x08, sizeof elems);
    if (elem_count > 0u && elems != nullptr) {
        for (uint32_t i = 0; i < elem_count; ++i) {
            const uint8_t* elem = elems[i];
            if (!elem || (elem[0x18] & 2u) == 0u)
                continue;
            DirtyElemSnap snap{};
            snap.elem = elem;
            std::memcpy(&snap.pool_idx, elem + 0x10, sizeof snap.pool_idx);
            if (snap.pool_idx == 3u) {
                uint64_t src_ptr = 0;
                std::memcpy(&src_ptr, elem + 0x30, sizeof src_ptr);
                snap.p3_dirty = (elem[0x28] == 1u && src_ptr != 0u);
            } else if (snap.pool_idx == 10u) {
                uint32_t rec_cnt = 0;
                const uint8_t* staging = nullptr;
                std::memcpy(&rec_cnt, elem + 0x124, sizeof rec_cnt);
                std::memcpy(&staging, elem + 0x128, sizeof staging);
                if (staging && rec_cnt > 0u) {
                    const uint32_t cap = std::min<uint32_t>(rec_cnt, 64u);
                    for (uint32_t k = 0; k < cap; ++k) {
                        if ((staging[size_t(k) * 0x1f8u + 0x1f0u] & 1u) != 0u)
                            snap.p10_dirty_mask |= (1ull << k);
                    }
                }
            } else if (snap.pool_idx == 18u) {
                snap.p18_dirty = (elem[0x22c] & 2u) != 0u;
            }
            push_snap(snap);
        }
    }

    const uint32_t ret_slot = host_orig_sub390_commit(owner);

    auto commit_fn = g_state.sink_commit_frame_arena_spans.load(std::memory_order_acquire);
    if (!commit_fn)
        return ret_slot;

    constexpr size_t kStackSpanCap = 64u;
    host::gfx::memory::FrameArenaSpan stack_spans[kStackSpanCap];
    std::vector<host::gfx::memory::FrameArenaSpan> heap_spans;
    size_t span_count = 0;

    auto push_span = [&](uint64_t va, uint64_t bytes) noexcept {
        if (!va || !bytes)
            return;
        if (__builtin_expect(heap_spans.empty() && span_count < kStackSpanCap, 1)) {
            stack_spans[span_count++] = {va, bytes};
        } else {
            if (heap_spans.empty()) {
                heap_spans.reserve(kStackSpanCap * 2u);
                heap_spans.assign(stack_spans, stack_spans + span_count);
            }
            heap_spans.push_back({va, bytes});
            ++span_count;
        }
    };

    const uint8_t* const reg = host_ge_sub390_commit_registry_ptr;
    uint32_t reg_count = 0;
    if (reg)
        std::memcpy(&reg_count, reg + 0x04, sizeof reg_count);

    const DirtyElemSnap* const snaps = heap_snaps.empty() ? stack_snaps : heap_snaps.data();
    for (size_t i = 0; i < snap_count; ++i) {
        const DirtyElemSnap& s = snaps[i];
        const uint8_t* const elem = s.elem;

        // Primary pool slot (committed iff dirty bit 1 was cleared and slot >= 0).
        int32_t slot = -1;
        std::memcpy(&slot, elem + 0x14, sizeof slot);
        if ((elem[0x18] & 2u) == 0u && slot >= 0 && reg && s.pool_idx < reg_count) {
            const uint8_t* pool_obj = nullptr;
            std::memcpy(&pool_obj, reg + 0x08 + size_t(s.pool_idx) * 8u, sizeof pool_obj);
            if (pool_obj) {
                uint64_t slot_base = 0;
                uint32_t elem_size = 0;
                std::memcpy(&slot_base, pool_obj + 0x10, sizeof slot_base);
                std::memcpy(&elem_size, pool_obj + 0x20, sizeof elem_size);
                if (slot_base && elem_size)
                    push_span(slot_base + uint64_t(slot) * uint64_t(elem_size), elem_size);
            }
        }

        // Auxiliary pool writes for Pools 3, 6, 10, 18.
        if (s.pool_idx == 3u && s.p3_dirty) {
            int32_t raw_slot = -1;
            std::memcpy(&raw_slot, elem + 0x20, sizeof raw_slot);
            if (raw_slot >= 0 && host_ge_sub390_commit_pool3_buf_ptr) {
                const uint8_t* pool = *host_ge_sub390_commit_pool3_buf_ptr;
                if (pool) {
                    uint64_t base = 0, stride = 0;
                    std::memcpy(&base, pool + 0x10, sizeof base);
                    std::memcpy(&stride, pool + 0x28, sizeof stride);
                    const uint32_t aux_slot = static_cast<uint32_t>(raw_slot) >> 4;
                    if (base && stride)
                        push_span(base + uint64_t(aux_slot) * stride, 0x100ull);
                }
            }
        } else if (s.pool_idx == 6u) {
            int32_t first_index = -1;
            uint32_t index_count = 0;
            std::memcpy(&first_index, elem + 0x24, sizeof first_index);
            std::memcpy(&index_count, elem + 0x3c, sizeof index_count);
            if (first_index >= 0 && index_count > 0u && host_ge_sub390_commit_ib_base_ptr) {
                const uint64_t ib_base = *host_ge_sub390_commit_ib_base_ptr;
                if (ib_base)
                    push_span(ib_base + uint64_t(first_index) * 2ull, uint64_t(index_count) * 2ull);
            }
            int32_t first_vertex = -1;
            uint32_t vertex_count = 0;
            std::memcpy(&first_vertex, elem + 0x20, sizeof first_vertex);
            std::memcpy(&vertex_count, elem + 0x2c, sizeof vertex_count);
            if (first_vertex >= 0 && vertex_count > 0u && host_ge_sub390_commit_vb_base_ptr) {
                const uint64_t vb_base = *host_ge_sub390_commit_vb_base_ptr;
                if (vb_base)
                    push_span(vb_base + uint64_t(first_vertex) * 0x1cull, uint64_t(vertex_count) * 0x1cull);
            }
        } else if (s.pool_idx == 10u && s.p10_dirty_mask != 0ull) {
            if (host_ge_sub390_commit_srv_pool_buf_ptr) {
                const uint8_t* pool = *host_ge_sub390_commit_srv_pool_buf_ptr;
                if (pool) {
                    uint64_t base = 0, stride = 0;
                    std::memcpy(&base, pool + 0x10, sizeof base);
                    std::memcpy(&stride, pool + 0x28, sizeof stride);
                    if (base && stride) {
                        uint64_t mask = s.p10_dirty_mask;
                        while (mask) {
                            const uint32_t k = static_cast<uint32_t>(__builtin_ctzll(mask));
                            mask &= mask - 1ull;
                            int32_t srv_idx = -1;
                            std::memcpy(&srv_idx, elem + 0x20 + size_t(k) * 4u, sizeof srv_idx);
                            if (srv_idx >= 0) {
                                const uint32_t aux_slot = static_cast<uint32_t>(srv_idx) / 3u;
                                push_span(base + uint64_t(aux_slot) * stride, 0x12cull);
                            }
                        }
                    }
                }
            }
        } else if (s.pool_idx == 18u && s.p18_dirty) {
            int32_t blob_slot = -1;
            std::memcpy(&blob_slot, elem + 0xc0, sizeof blob_slot);
            if ((elem[0x22c] & 2u) == 0u && blob_slot >= 0 && host_ge_sub390_commit_blob500_buf_ptr) {
                const uint8_t* pool = *host_ge_sub390_commit_blob500_buf_ptr;
                if (pool) {
                    uint64_t base = 0, stride = 0;
                    std::memcpy(&base, pool + 0x10, sizeof base);
                    std::memcpy(&stride, pool + 0x28, sizeof stride);
                    if (base && stride)
                        push_span(base + uint64_t(blob_slot) * stride, 0x500ull);
                }
            }
        }
    }

    if (span_count > 0u) {
        const host::gfx::memory::FrameArenaSpan* const spans = heap_spans.empty() ? stack_spans : heap_spans.data();
        commit_fn(g_state.sink_ctx.load(std::memory_order_relaxed), spans, span_count, host_ge_sub390_commit_site);
    }
    return ret_slot;
}

__attribute__((ms_abi)) void host_ge_on_sub390_boot_publish() noexcept {
    if (!host_ge_sub390_boot_base_ptr || !host_ge_sub390_boot_size_ptr)
        return;
    const uint64_t va = *host_ge_sub390_boot_base_ptr;
    const uint64_t bytes = *host_ge_sub390_boot_size_ptr;
    if (va && bytes) {
        if (auto fn = g_state.sink_observe_sub390_layout.load(std::memory_order_acquire)) {
            constexpr uint32_t kVerifiedSub390PoolCount = 24u; // 0x140cc0f80 (read): fixed 24-pool Range E registry
            host::gfx::memory::Sub390PrimaryPoolDesc pools[kVerifiedSub390PoolCount]{};
            size_t pool_count = 0;
            if (const uint8_t* reg = host_ge_sub390_boot_registry_ptr) {
                uint32_t count = 0;
                std::memcpy(&count, reg + 0x04, sizeof count);
                if (count <= kVerifiedSub390PoolCount) {
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint8_t* obj = nullptr;
                        std::memcpy(&obj, reg + 0x08 + size_t(i) * 8u, sizeof obj);
                        if (!obj)
                            continue;
                        const uint8_t* used_flags = nullptr;
                        uint64_t slot_base = 0;
                        uint32_t elem_size = 0, elem_count = 0;
                        std::memcpy(&used_flags, obj + 0x00, sizeof used_flags);
                        std::memcpy(&slot_base, obj + 0x10, sizeof slot_base);
                        std::memcpy(&elem_size, obj + 0x20, sizeof elem_size);
                        std::memcpy(&elem_count, obj + 0x24, sizeof elem_count);
                        const uint64_t span_bytes = uint64_t(elem_size) * uint64_t(elem_count);
                        if (used_flags && slot_base >= va && span_bytes > 0 && slot_base + span_bytes <= va + bytes)
                            pools[pool_count++] = {slot_base, elem_size, elem_count, used_flags};
                    }
                }
            }
            fn(g_state.sink_ctx.load(std::memory_order_relaxed), va, bytes, pools, pool_count);
        }
        if (auto reg_fn = g_state.sink_observe_frame_arena_check_ring.load(std::memory_order_acquire)) {
            if (host_ge_sub390_vb_bytes_ptr && host_ge_sub390_vb_base_ptr) {
                const uint64_t vb_bytes = *host_ge_sub390_vb_bytes_ptr;
                const uint64_t vb_base = *host_ge_sub390_vb_base_ptr;
                if (vb_bytes > 0u && vb_base >= va && vb_base + vb_bytes <= va + bytes)
                    reg_fn(g_state.sink_ctx.load(std::memory_order_relaxed),
                           host::gfx::memory::FrameArenaCheckRingId::Sub390MeshVb, vb_base, vb_bytes, 2u);
            }
        }
        host_ge_on_explicit_writeback(va, bytes, host_ge_sub390_boot_site);
    }
}

__attribute__((ms_abi)) uint64_t host_ge_on_range_e_suffix_redirect(uint64_t range_e_base,
                                                                    uint64_t p2_offset_in_range_e,
                                                                    uint64_t range_e_c_off) noexcept {
    if (auto fn = g_state.sink_allocate_direct_frame_arena_suffix.load(std::memory_order_acquire)) {
        uint64_t wb_va = 0;
        uint64_t wb_size = 0;
        if (fn(g_state.sink_ctx.load(std::memory_order_relaxed), range_e_base, p2_offset_in_range_e, &wb_va,
               &wb_size) &&
            wb_va && wb_size) {
            g_direct_suffix_c_off.store(range_e_c_off + p2_offset_in_range_e, std::memory_order_relaxed);
            g_direct_suffix_wb_size.store(wb_size, std::memory_order_relaxed);
            g_direct_suffix_wb_va.store(wb_va, std::memory_order_release);
            return wb_va - p2_offset_in_range_e;
        }
    }
    return range_e_base;
}

__attribute__((ms_abi)) uint64_t host_ge_range_e_suffix_offset(uint64_t ptr) noexcept {
    const uint64_t* const rc_ptr = g_range_e_suffix_range_c_base_ptr;
    return rc_ptr ? range_e_suffix_offset_from(ptr, *rc_ptr) : 0ull;
}

__attribute__((ms_abi)) void host_ge_range_e_suffix_bind_cbv_gfx(uint64_t ctx, uint64_t slot, uint64_t ptr,
                                                                 uint64_t size) noexcept {
    const uint64_t* const rc_ptr = g_range_e_suffix_bind_cbv_gfx_rc_base_ptr;
    const uint64_t base = rc_ptr ? *rc_ptr : 0ull;
    const uint32_t off = static_cast<uint32_t>(range_e_suffix_offset_from(ptr, base));
    if (auto fn = g_range_e_suffix_bind_cbv_gfx_callee)
        fn(ctx, slot, base, off, size);
}

__attribute__((ms_abi)) void host_ge_range_e_suffix_bind_cbv_cmp(uint64_t ctx, uint64_t slot, uint64_t ptr,
                                                                 uint64_t size) noexcept {
    const uint64_t* const rc_ptr = g_range_e_suffix_bind_cbv_cmp_rc_base_ptr;
    const uint64_t base = rc_ptr ? *rc_ptr : 0ull;
    const uint32_t off = static_cast<uint32_t>(range_e_suffix_offset_from(ptr, base));
    if (auto fn = g_range_e_suffix_bind_cbv_cmp_callee)
        fn(ctx, slot, base, off, size);
}

} // extern "C"

uint64_t game_events_translate_gpu_to_cpu_arena_va(uint64_t gpu_va, uint64_t alias_base, uint64_t alias_size) noexcept {
    return ge::translate_arena_va_lockfree(gpu_va, ArenaVaDir::GpuToCpu, /*strict=*/true, alias_base, alias_size);
}

uint64_t game_events_translate_cpu_to_gpu_arena_va(uint64_t va) noexcept {
    return ge::translate_arena_va_lockfree(va, ArenaVaDir::CpuToGpu, /*strict=*/false);
}

void* game_events_explicit_writeback_entry() {
    return reinterpret_cast<void*>(&host_ge_explicit_writeback_stub);
}
void* game_events_range_e_layout_entry() {
    return reinterpret_cast<void*>(&host_ge_range_e_layout_stub);
}
void* game_events_range_e_suffix_redirect_entry() {
    return reinterpret_cast<void*>(&host_ge_range_e_suffix_redirect_stub);
}
void* game_events_range_e_suffix_offset_entry() {
    return reinterpret_cast<void*>(&host_ge_range_e_suffix_offset);
}
void* game_events_range_e_suffix_bind_cbv_gfx_entry() {
    return reinterpret_cast<void*>(&host_ge_range_e_suffix_bind_cbv_gfx);
}
void* game_events_range_e_suffix_bind_cbv_cmp_entry() {
    return reinterpret_cast<void*>(&host_ge_range_e_suffix_bind_cbv_cmp);
}
void* game_events_range_de_rotate_check_entry() {
    return reinterpret_cast<void*>(&host_ge_range_de_rotate_check_stub);
}
void* game_events_sub390_retire_check_entry() {
    return reinterpret_cast<void*>(&host_ge_sub390_retire_check_stub);
}
void* game_events_subpage_virtual_alloc_enter_entry() {
    return reinterpret_cast<void*>(&host_mem_subpage_alloc_enter_stub);
}
void* game_events_subpage_virtual_alloc_op_entry() {
    return reinterpret_cast<void*>(&host_mem_subpage_alloc_op_stub);
}
void* game_events_subpage_virtual_find_entry() {
    return reinterpret_cast<void*>(&host_mem_subpage_find_virtual_stub);
}
void* game_events_subpage_virtual_free_op_entry() {
    return reinterpret_cast<void*>(&host_mem_subpage_free_op_stub);
}
void* game_events_sub390_commit_entry() {
    return reinterpret_cast<void*>(&host_ge_sub390_commit);
}
void* game_events_sub390_boot_publish_entry() {
    return reinterpret_cast<void*>(&host_ge_sub390_boot_publish_stub);
}

bool game_events_on_explicit_writeback_applied(const PatchSite& p, std::string&) {
    host_ge_writeback_resume = p.resume;
    (void)ge::event_log_limit();
    g_state.writeback_applied.store(true, std::memory_order_release);
    return true;
}

bool game_events_on_range_e_layout_applied(const PatchSite& p, std::string& err) {
    // The pools' ring table (gfx_range_d_e_pool_rings): 0x18-byte rows, Pool 2 at row 2 (first
    // entry starts Range E's GPU-read-only suffix), Pool 3 at row 3.
    constexpr uint64_t kPool2Ring = 2 * 0x18;
    uint64_t rings = 0, base = 0, sub390 = 0, sub398 = 0;
    if (!p.target("pool_rings", rings, err) || !p.target("range_e_base", base, err) ||
        !p.target("sub390_base", sub390, err) || !p.target("sub390_size", sub398, err))
        return false;
    host_ge_range_e_p2_ptr = reinterpret_cast<const uint64_t*>(rings + kPool2Ring);
    host_ge_range_e_base_ptr = reinterpret_cast<const uint64_t*>(base);
    host_ge_range_e_p2_has_full_rings = true;
    return true;
}

bool game_events_on_range_e_suffix_redirect_applied(const PatchSite& p, std::string&) {
    host_ge_range_e_suffix_redirect_resume = p.resume;
    return true;
}

bool game_events_on_range_e_suffix_offset_applied(const PatchSite& p, std::string& err) {
    uint64_t range_c_base = 0;
    if (!p.target("range_c_base", range_c_base, err))
        return false;
    g_range_e_suffix_range_c_base_ptr = reinterpret_cast<const uint64_t*>(range_c_base);
    return true;
}

bool game_events_on_range_e_suffix_bind_cbv_gfx_applied(const PatchSite& p, std::string& err) {
    uint64_t range_c_base = 0, callee = 0;
    if (!p.target("range_c_base", range_c_base, err) || !p.target("bind_transient_cbv", callee, err))
        return false;
    g_range_e_suffix_bind_cbv_gfx_rc_base_ptr = reinterpret_cast<const uint64_t*>(range_c_base);
    g_range_e_suffix_bind_cbv_gfx_callee = reinterpret_cast<BindTransientCbvFn>(callee);
    return true;
}

bool game_events_on_range_e_suffix_bind_cbv_cmp_applied(const PatchSite& p, std::string& err) {
    uint64_t range_c_base = 0, callee = 0;
    if (!p.target("range_c_base", range_c_base, err) || !p.target("bind_transient_cbv", callee, err))
        return false;
    g_range_e_suffix_bind_cbv_cmp_rc_base_ptr = reinterpret_cast<const uint64_t*>(range_c_base);
    g_range_e_suffix_bind_cbv_cmp_callee = reinterpret_cast<BindTransientCbvFn>(callee);
    return true;
}

bool game_events_on_range_de_rotate_check_applied(const PatchSite& p, std::string& err) {
    uint64_t rings = 0, sizes = 0, counts = 0, indices = 0, pool5_base = 0;
    if (!p.target("pool_rings", rings, err) || !p.target("pool_sizes", sizes, err) ||
        !p.target("pool_counts", counts, err) || !p.target("pool_indices", indices, err) ||
        !p.target("pool5_base", pool5_base, err))
        return false;
    host_ge_range_de_pool_rings_ptr = reinterpret_cast<const uint64_t*>(rings);
    host_ge_range_de_pool_sizes_ptr = reinterpret_cast<const uint32_t*>(sizes);
    host_ge_range_de_pool_counts_ptr = reinterpret_cast<const uint32_t*>(counts);
    host_ge_range_de_pool_indices_ptr = reinterpret_cast<const uint8_t*>(indices);
    host_ge_range_de_pool5_base_ptr = reinterpret_cast<uint64_t*>(pool5_base);
    return true;
}

bool game_events_on_sub390_retire_check_applied(const PatchSite& p, std::string& err) {
    uint64_t mesh_bank = 0, vb_bytes = 0, vb_base = 0, ib_bytes = 0, ib_base = 0, ib_cursor = 0;
    if (!p.target("mesh_bank", mesh_bank, err) || !p.target("vb_bank_bytes", vb_bytes, err) ||
        !p.target("vb_base", vb_base, err) || !p.target("ib_bank_bytes", ib_bytes, err) ||
        !p.target("ib_base", ib_base, err) || !p.target("ib_cursor", ib_cursor, err))
        return false;
    host_ge_sub390_mesh_bank_ptr = reinterpret_cast<const uint32_t*>(mesh_bank);
    host_ge_sub390_vb_bytes_ptr = reinterpret_cast<const uint64_t*>(vb_bytes);
    host_ge_sub390_vb_base_ptr = reinterpret_cast<const uint64_t*>(vb_base);
    host_ge_sub390_ib_bytes_ptr = reinterpret_cast<const uint64_t*>(ib_bytes);
    host_ge_sub390_ib_base_ptr = reinterpret_cast<const uint64_t*>(ib_base);
    host_ge_sub390_ib_cursor_ptr = reinterpret_cast<uint32_t*>(ib_cursor);
    return true;
}

bool game_events_on_subpage_virtual_alloc_enter_applied(const PatchSite& p, std::string&) {
    host_mem_subpage_alloc_enter_resume = p.resume;
    return true;
}

bool game_events_on_subpage_virtual_alloc_op_applied(const PatchSite& p, std::string&) {
    host_mem_subpage_alloc_op_resume = p.resume;
    return true;
}

bool game_events_on_subpage_virtual_find_applied(const PatchSite& p, std::string& err) {
    if (!p.target("page_table", host_mem_subpage_find_pt_addr, err) ||
        !p.target("found_head", host_mem_subpage_find_head, err) ||
        !p.target("found_unlinked", host_mem_subpage_find_unlinked, err) ||
        !p.target("not_found", host_mem_subpage_find_not_found, err))
        return false;
    host::gfx::memory::game_budgets_set_page_table_global(host_mem_subpage_find_pt_addr);
    return true;
}

bool game_events_on_subpage_virtual_free_op_applied(const PatchSite& p, std::string& err) {
    if (!p.target("page_table", host_mem_subpage_free_pt_addr, err))
        return false;
    host::gfx::memory::game_budgets_set_page_table_global(host_mem_subpage_free_pt_addr);
    host_mem_subpage_free_op_resume = p.resume;
    return true;
}

bool game_events_on_sub390_commit_applied(const PatchSite& p, std::string& err) {
    uint64_t reg = 0, p3 = 0, vb = 0, ib = 0, srv = 0, blob = 0;
    if (!p.target("sub390_registry", reg, err) || !p.target("pool3_buffer", p3, err) || !p.target("vb_base", vb, err) ||
        !p.target("ib_base", ib, err) || !p.target("srv_pool_buffer", srv, err) ||
        !p.target("blob500_pool_buffer", blob, err))
        return false;
    host_ge_sub390_commit_registry_ptr = reinterpret_cast<const uint8_t*>(reg);
    host_ge_sub390_commit_pool3_buf_ptr = reinterpret_cast<const uint8_t* const*>(p3);
    host_ge_sub390_commit_vb_base_ptr = reinterpret_cast<const uint64_t*>(vb);
    host_ge_sub390_commit_ib_base_ptr = reinterpret_cast<const uint64_t*>(ib);
    host_ge_sub390_commit_srv_pool_buf_ptr = reinterpret_cast<const uint8_t* const*>(srv);
    host_ge_sub390_commit_blob500_buf_ptr = reinterpret_cast<const uint8_t* const*>(blob);
    host_ge_sub390_commit_site = p.site;
    host_ge_sub390_commit_resume = p.resume;
    g_state.sub390_writers_mask.fetch_or(1u << 0, std::memory_order_release);
    return true;
}

bool game_events_on_sub390_boot_publish_applied(const PatchSite& p, std::string& err) {
    uint64_t base_ptr = 0, size_ptr = 0, reg_ptr = 0;
    if (!p.target("sub390_base", base_ptr, err) || !p.target("sub390_size", size_ptr, err))
        return false;
    std::string reg_err;
    if (p.target("sub390_registry", reg_ptr, reg_err))
        host_ge_sub390_boot_registry_ptr = reinterpret_cast<const uint8_t*>(reg_ptr);
    else
        host_ge_sub390_boot_registry_ptr = nullptr;
    host_ge_sub390_boot_base_ptr = reinterpret_cast<const uint64_t*>(base_ptr);
    host_ge_sub390_boot_size_ptr = reinterpret_cast<const uint64_t*>(size_ptr);
    host_ge_sub390_boot_site = p.site;
    (void)ge::event_log_limit();
    g_state.sub390_writers_mask.fetch_or(1u << 1, std::memory_order_release);
    return true;
}

void game_events_bind_explicit_writeback_for_test(uint64_t resume) {
    host_ge_writeback_resume = resume;
    g_state.writeback_applied.store(true, std::memory_order_release);
}

void game_events_bind_range_e_layout_for_test(const uint64_t* base_ptr, const uint64_t* p2_ptr, bool has_full_rings) {
    host_ge_range_e_base_ptr = base_ptr;
    host_ge_range_e_p2_ptr = p2_ptr;
    host_ge_range_e_p2_has_full_rings = has_full_rings;
}

void game_events_bind_range_e_suffix_redirect_for_test(uint64_t resume) noexcept {
    host_ge_range_e_suffix_redirect_resume = resume;
}

void game_events_bind_range_e_suffix_offset_for_test(const uint64_t* range_c_base_ptr) noexcept {
    g_range_e_suffix_range_c_base_ptr = range_c_base_ptr;
}

void game_events_bind_range_e_suffix_bind_cbv_for_test(const uint64_t* range_c_base_ptr, void* gfx_callee,
                                                       void* cmp_callee) noexcept {
    g_range_e_suffix_bind_cbv_gfx_rc_base_ptr = range_c_base_ptr;
    g_range_e_suffix_bind_cbv_cmp_rc_base_ptr = range_c_base_ptr;
    g_range_e_suffix_bind_cbv_gfx_callee = reinterpret_cast<BindTransientCbvFn>(gfx_callee);
    g_range_e_suffix_bind_cbv_cmp_callee = reinterpret_cast<BindTransientCbvFn>(cmp_callee);
}

void game_events_bind_range_de_rotate_check_for_test(const uint64_t* rings_ptr, const uint32_t* sizes_ptr,
                                                     const uint32_t* counts_ptr, const uint8_t* indices_ptr,
                                                     uint64_t* pool5_base_ptr) {
    host_ge_range_de_pool_rings_ptr = rings_ptr;
    host_ge_range_de_pool_sizes_ptr = sizes_ptr;
    host_ge_range_de_pool_counts_ptr = counts_ptr;
    host_ge_range_de_pool_indices_ptr = indices_ptr;
    host_ge_range_de_pool5_base_ptr = pool5_base_ptr;
}

void game_events_bind_sub390_retire_check_for_test(const uint32_t* mesh_bank_ptr, const uint64_t* vb_bytes_ptr,
                                                   const uint64_t* vb_base_ptr, const uint64_t* ib_bytes_ptr,
                                                   const uint64_t* ib_base_ptr, uint32_t* ib_cursor_ptr) {
    host_ge_sub390_mesh_bank_ptr = mesh_bank_ptr;
    host_ge_sub390_vb_bytes_ptr = vb_bytes_ptr;
    host_ge_sub390_vb_base_ptr = vb_base_ptr;
    host_ge_sub390_ib_bytes_ptr = ib_bytes_ptr;
    host_ge_sub390_ib_base_ptr = ib_base_ptr;
    host_ge_sub390_ib_cursor_ptr = ib_cursor_ptr;
}

void game_events_bind_subpage_virtual_for_test(uint64_t alloc_enter_resume, uint64_t alloc_op_resume,
                                               uint64_t find_pt_addr, uint64_t find_head, uint64_t find_unlinked,
                                               uint64_t find_not_found, uint64_t free_pt_addr,
                                               uint64_t free_op_resume) {
    host_mem_subpage_alloc_enter_resume = alloc_enter_resume;
    host_mem_subpage_alloc_op_resume = alloc_op_resume;
    host_mem_subpage_find_pt_addr = find_pt_addr;
    host_mem_subpage_find_head = find_head;
    host_mem_subpage_find_unlinked = find_unlinked;
    host_mem_subpage_find_not_found = find_not_found;
    host_mem_subpage_free_pt_addr = free_pt_addr;
    host_mem_subpage_free_op_resume = free_op_resume;
    host::gfx::memory::game_budgets_set_page_table_global(find_pt_addr ? find_pt_addr : free_pt_addr);
}

void game_events_bind_sub390_commit_for_test(uint64_t resume, uint64_t site, const uint8_t* registry_ptr,
                                             const uint8_t* const* pool3_buf_ptr, const uint64_t* vb_base_ptr,
                                             const uint64_t* ib_base_ptr, const uint8_t* const* srv_pool_buf_ptr,
                                             const uint8_t* const* blob500_buf_ptr) {
    host_ge_sub390_commit_resume = resume;
    host_ge_sub390_commit_site = site;
    host_ge_sub390_commit_registry_ptr = registry_ptr;
    host_ge_sub390_commit_pool3_buf_ptr = pool3_buf_ptr;
    host_ge_sub390_commit_vb_base_ptr = vb_base_ptr;
    host_ge_sub390_commit_ib_base_ptr = ib_base_ptr;
    host_ge_sub390_commit_srv_pool_buf_ptr = srv_pool_buf_ptr;
    host_ge_sub390_commit_blob500_buf_ptr = blob500_buf_ptr;
    g_state.sub390_writers_mask.fetch_or(1u << 0, std::memory_order_release);
}

void game_events_bind_sub390_boot_publish_for_test(const uint64_t* base_ptr, const uint64_t* size_ptr, uint64_t site) {
    host_ge_sub390_boot_base_ptr = base_ptr;
    host_ge_sub390_boot_size_ptr = size_ptr;
    host_ge_sub390_boot_site = site;
    g_state.sub390_writers_mask.fetch_or(1u << 1, std::memory_order_release);
}

} // namespace host::app
