#pragma once

// The game's own GPU memory budgets (grcGpuHeap_SetMemoryBudgets 0x142479690, read), as this host sets them at boot and
// steers them dynamically at runtime for the discrete GPU it runs on. The game streams inside them: the page-pool
// budget sizes the physical-page streaming pool at boot (strPagePool_InitPhysicalPool 0x141e6c110 uses the pre-reserved
// 24 GiB mem_game_reserve when present, falling back to a 4x-budget VA reservation only when absent), and all five
// budgets are read dynamically every frame by the game's streaming pressure and eviction loops. The named code patch
// memory.budgets (native/mods/patches) replaces grcGpuHeap_SetMemoryBudgets with a jump to game_budgets_entry(), and
// the paired shrink-safety patches (memory.budgets_clamp_batch, memory.budgets_subpage_jae, memory.budgets_clamp_free)
// make live budget reductions safe whenever current usage temporarily exceeds the lowered budget.

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>

namespace host::gfx::memory {

// Lightweight snapshot of the guest streaming-arena 64 KiB page table (mem_arena_page_table 0x1471bfb08, entry count
// at +0x10 = 0x1471bfb18; read from strPagePool_InitPageTables 0x14555b0f0, memArena_BuddyAlloc 0x145238780,
// memArena_TakeSubpageRun 0x145238590, memArena_BuddyPushFree 0x145238960, memArena_BuddyFreeBlock 0x14221b7d0,
// memPageCommandQueue_QueueCommand 0x14221bad0, memArena_SetPageFlags 0x14555b2c0, strPagePool_SetPoolFrame
// 0x1455aa6a0, and memArena_DetachPoolFrame 0x14221ba60). Entry bits (memArenaPageEntryShift / memArenaPageEntryMask):
//   bits 0..14:  block-head 15-bit use count (non-zero = live; memArena_DetachPoolFrame tests (e & 0x7fff) != 0;
//                zeroed by memArena_BuddyPushFree)
//   bits 15..19: buddy order (< 0x18); when bits 18 and 19 are both set (0xc0000), the entry is in subpage form and
//                bits 2..17 hold a 16-bit used mask of 4 KiB sub-pages (bits 0..1 keep the low use-count bits)
//   bits 20..40: pool_frame (or free-list prev link on a free buddy block); 0x1fffff sentinel when detached / unmapped
//                / list head (memArena_DetachPoolFrame writes 0x1fffff without clearing bits 62/63;
//                memArena_BuddyFreeBlock clears bits 62/63 when freeing a block)
//   bits 41..61: next page index of buddy or subpage free lists (0x1fffff = end)
//   bit 62:      CPU-mapped (op != 2: op=0 CPU+GPU or op=1 CPU-only)
//   bit 63:      GPU-mapped (op != 1 || mem_page_pool_va == 0, memPageCommandQueue_QueueCommand 0x14221bad0, read)
// Caveats:
//   - A page is live-backed iff pool_frame != 0x1fffff && (bit 62 || bit 63) (memArena_DetachPoolFrame leaves bits
//     62/63 intact alongside 0x1fffff, so checking pool_frame != 0x1fffff is mandatory; free buddy blocks have bits
//     62/63 cleared by memArena_BuddyFreeBlock before their prev link is stored in bits 20..40).
//   - Bits 62/63 can be transiently stale in the window between strPagePool_SetPoolFrame and the queued map command.
struct ArenaPageTableStats {
    bool valid = false;
    uint64_t table_entries = 0;      // arena page-table capacity (*(&mem_arena_page_table + 2))
    uint64_t total_mapped_pages = 0; // live backed 64 KiB pages (op=0 + op=1 + op=2)
    uint64_t gpu_mapped_pages = 0;   // live GPU-mapped 64 KiB pages (bit 63 == 1: op=0 + op=2)
    uint64_t cpu_only_pages = 0;     // live CPU-only op=1 64 KiB pages (bit 62 == 1 && bit 63 == 0)
    uint64_t cpu_gpu_pages = 0;      // live op=0 CPU+GPU 64 KiB pages (bit 62 == 1 && bit 63 == 1)
    uint64_t gpu_only_pages = 0;     // live op=2 GPU-only 64 KiB pages (bit 62 == 0 && bit 63 == 1)

    uint64_t total_mapped_bytes() const noexcept { return total_mapped_pages << 16; }
    uint64_t gpu_mapped_bytes() const noexcept { return gpu_mapped_pages << 16; }
    uint64_t cpu_only_bytes() const noexcept { return cpu_only_pages << 16; }
    uint64_t cpu_gpu_bytes() const noexcept { return cpu_gpu_pages << 16; }
    uint64_t gpu_only_bytes() const noexcept { return gpu_only_pages << 16; }
};

namespace detail {

// Header-only process-wide binding so app adapters (compiled into standalone tests without host_gfx) can sample the
// guest page table at stop-report time with zero link dependency.
struct ArenaPageTableState {
    std::atomic<const uint64_t* const*> table_ptr_slot{nullptr};
    std::atomic<const uint32_t*> count_ptr{nullptr};
};

inline ArenaPageTableState& arena_page_table_state() noexcept {
    static ArenaPageTableState* const s = new ArenaPageTableState();
    return *s;
}

} // namespace detail

// Binds the guest's mem_arena_page_table pointer slot (0x1471bfb08) and uint32 entry count (0x1471bfb18).
inline void game_budgets_set_page_table_ptrs(const uint64_t* const* table_ptr_slot,
                                             const uint32_t* count_ptr) noexcept {
    auto& s = detail::arena_page_table_state();
    s.table_ptr_slot.store(table_ptr_slot, std::memory_order_release);
    s.count_ptr.store(count_ptr, std::memory_order_release);
}

// Binds from the address of the mem_arena_page_table global (0x1471bfb08; count sits at +0x10 = 0x1471bfb18, read).
inline void game_budgets_set_page_table_global(uint64_t pt_global_addr) noexcept {
    if (!pt_global_addr) {
        game_budgets_set_page_table_ptrs(nullptr, nullptr);
        return;
    }
    game_budgets_set_page_table_ptrs(reinterpret_cast<const uint64_t* const*>(pt_global_addr),
                                     reinterpret_cast<const uint32_t*>(pt_global_addr + 0x10));
}

// Lock-free point lookup of one 64 KiB page index in the guest arena page table (mem_arena_page_table 0x1471bfb08).
// Returns true iff the table is bound, `page_idx` is in range, and the entry is a live CPU-only (op=1) page
// (pool_frame != 0x1fffff && bit 62 == 1 && bit 63 == 0). Intended for checking-mode invariant verification only.
inline bool game_budgets_is_arena_page_cpu_only(uint64_t page_idx, uint64_t* out_entry = nullptr) noexcept {
    const auto& s = detail::arena_page_table_state();
    const uint64_t* const* slot = s.table_ptr_slot.load(std::memory_order_acquire);
    const uint32_t* count_p = s.count_ptr.load(std::memory_order_acquire);
    if (!slot || !count_p)
        return false;
    const uint32_t count = __atomic_load_n(count_p, __ATOMIC_ACQUIRE);
    const uint64_t* table = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (!table || count == 0 || count > 0x1fffffu || page_idx >= count)
        return false;
    const uint64_t e = __atomic_load_n(&table[page_idx], __ATOMIC_RELAXED);
    constexpr uint64_t kPoolFrameMask = 0x1fffffull << 20;
    constexpr uint64_t kCpuMappedBit = 1ull << 62;
    constexpr uint64_t kGpuMappedBit = 1ull << 63;
    if ((e & kPoolFrameMask) == kPoolFrameMask)
        return false;
    const bool cpu_only = (e & kCpuMappedBit) != 0 && (e & kGpuMappedBit) == 0;
    if (cpu_only && out_entry)
        *out_entry = e;
    return cpu_only;
}

// Lock-free point lookup of one 64 KiB page index in the guest arena page table (mem_arena_page_table 0x1471bfb08).
// Returns true iff the table is bound, `page_idx` is in range, and the entry is a live GPU-only (op=2) streamed
// texture page (pool_frame != 0x1fffff && bit 62 == 0 && bit 63 == 1). Op-2 streamed textures live in
// StreamedTextureManager's VkImages and detile directly from host RAM, so ArenaHeap skips allocating GPU buffers.
inline bool game_budgets_is_arena_page_op2(uint64_t page_idx, uint64_t* out_entry = nullptr) noexcept {
    const auto& s = detail::arena_page_table_state();
    const uint64_t* const* slot = s.table_ptr_slot.load(std::memory_order_acquire);
    const uint32_t* count_p = s.count_ptr.load(std::memory_order_acquire);
    if (!slot || !count_p)
        return false;
    const uint32_t count = __atomic_load_n(count_p, __ATOMIC_ACQUIRE);
    const uint64_t* table = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (!table || count == 0 || count > 0x1fffffu || page_idx >= count)
        return false;
    const uint64_t e = __atomic_load_n(&table[page_idx], __ATOMIC_RELAXED);
    constexpr uint64_t kPoolFrameMask = 0x1fffffull << 20;
    constexpr uint64_t kCpuMappedBit = 1ull << 62;
    constexpr uint64_t kGpuMappedBit = 1ull << 63;
    if ((e & kPoolFrameMask) == kPoolFrameMask)
        return false;
    const bool op2_only = (e & kCpuMappedBit) == 0 && (e & kGpuMappedBit) != 0;
    if (op2_only && out_entry)
        *out_entry = e;
    return op2_only;
}

// Lock-free raw read of one 64 KiB page entry in mem_arena_page_table for diagnostic stop reports.
inline bool game_budgets_read_arena_page_pte(uint64_t page_idx, uint64_t& out_entry) noexcept {
    const auto& s = detail::arena_page_table_state();
    const uint64_t* const* slot = s.table_ptr_slot.load(std::memory_order_acquire);
    const uint32_t* count_p = s.count_ptr.load(std::memory_order_acquire);
    if (!slot || !count_p)
        return false;
    const uint32_t count = __atomic_load_n(count_p, __ATOMIC_ACQUIRE);
    const uint64_t* table = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (!table || count == 0 || count > 0x1fffffu || page_idx >= count)
        return false;
    out_entry = __atomic_load_n(&table[page_idx], __ATOMIC_RELAXED);
    return true;
}

// Decodes whether `page_idx` in mem_arena_page_table is a live CPU-only (op=1) mapping.
// Returns std::nullopt when the guest page table is unbound or `page_idx` is out of range; otherwise returns
// true for live op=1 (pool_frame != 0x1fffff && bit 62 == 1 && bit 63 == 0) and false for op=0 / op=2 / detached.
inline std::optional<bool> game_budgets_arena_page_is_cpu_only_opt(uint64_t page_idx) noexcept {
    uint64_t e = 0;
    if (!game_budgets_read_arena_page_pte(page_idx, e))
        return std::nullopt;
    constexpr uint64_t kPoolFrameMask = 0x1fffffull << 20;
    constexpr uint64_t kCpuMappedBit = 1ull << 62;
    constexpr uint64_t kGpuMappedBit = 1ull << 63;
    if ((e & kPoolFrameMask) == kPoolFrameMask)
        return false;
    return (e & kCpuMappedBit) != 0 && (e & kGpuMappedBit) == 0;
}

// Lock-free scan of the guest arena page table. Call ONLY at stop-report time (off-lock), never inside
// `flush_impl` or `DynamicBudgetController::step()`.
inline ArenaPageTableStats game_budgets_sample_page_table() noexcept {
    ArenaPageTableStats out{};
    const auto& s = detail::arena_page_table_state();
    const uint64_t* const* slot = s.table_ptr_slot.load(std::memory_order_acquire);
    const uint32_t* count_p = s.count_ptr.load(std::memory_order_acquire);
    if (!slot || !count_p)
        return out;
    const uint32_t count = __atomic_load_n(count_p, __ATOMIC_ACQUIRE);
    const uint64_t* table = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    // Page indices are 21-bit (0x1fffff is the sentinel in strPagePool_InitPageTables / memArena_DetachPoolFrame).
    if (!table || count == 0 || count > 0x1fffffu)
        return out;

    constexpr uint64_t kPoolFrameMask = 0x1fffffull << 20;
    constexpr uint64_t kCpuMappedBit = 1ull << 62;
    constexpr uint64_t kGpuMappedBit = 1ull << 63;

    uint64_t total = 0;
    uint64_t gpu = 0;
    uint64_t cpu_only = 0;
    uint64_t cpu_gpu = 0;
    uint64_t gpu_only = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t e = __atomic_load_n(&table[i], __ATOMIC_RELAXED);
        if ((e & kPoolFrameMask) == kPoolFrameMask)
            continue;
        const bool is_cpu = (e & kCpuMappedBit) != 0;
        const bool is_gpu = (e & kGpuMappedBit) != 0;
        if (!is_cpu && !is_gpu)
            continue;
        ++total;
        if (is_gpu) {
            ++gpu;
            if (is_cpu)
                ++cpu_gpu;
            else
                ++gpu_only;
        } else {
            ++cpu_only;
        }
    }
    out.valid = true;
    out.table_entries = count;
    out.total_mapped_pages = total;
    out.gpu_mapped_pages = gpu;
    out.cpu_only_pages = cpu_only;
    out.cpu_gpu_pages = cpu_gpu;
    out.gpu_only_pages = gpu_only;
    return out;
}

// The five budgets that differ by console (the rest of grcGpuHeap_SetMemoryBudgets's stores are fixed sizes, kept as
// the game has them). All five are read dynamically every frame through strStreamingBudgets_GetBudget (0x145097550)
// from strStreamingBudgets_ComputeOverBudgetMask (0x143e439f0), 0x141195990 and 0x145497190.
struct GameBudgets {
    uint64_t page_pool = 0; // mem_page_pool_budget 0x149c3e060: streaming page-pool byte cap (64 KiB aligned)
    // Table 0x1498d26e0 (g_StreamingCategoryBudgets, u64[11]) is read only through strStreamingBudgets_GetBudget(index)
    // = [0x1498d26e0 + index*8]; strStreamingBudgets_ComputeOverBudgetMask 0x143e439f0 compares indices 0..9
    // (0x143e43c56..0x143e43e6d) with g_StreamingCategoryUsedBytes (0x149c3e120) (read).
    // Index 10 (0x1498d2730) is read solely by strStreamingBudgets_UpdateReserveRamp (0x143e44701) as the reserve-ramp
    // floor (target_reserve = page_pool - slot10); stock leaves it 0 so latched pressure ramps reserve to the full pool
    // in 1 s. The host raises slot 10 to reserve_ramp_floor_for_pool(page_pool) to cap the ramp cleanly.
    uint64_t main = 0;          // slot 0 (0x1498d26e0): main texture groups & shared dictionaries (0x14096184a, read)
    uint64_t trim_and_bink = 0; // slot 1 (0x1498d26e8): explicit trim-group & Bink texture requests (0x141195b8e, read)
    // slot 2 (0x1498d26f0): render deps, wetness, placement IDs 31/32 AND stock composite model-admission ceiling input
    // (0x1401d8570, 0x140432f30 via strStreamingBudgets_GetCategory2Budget 0x145097530). Live VRAM cuts steer slot 2
    // for texture mips while memory.budgets_model_ceiling keeps model admission on the stable boot ceiling.
    uint64_t render_deps_and_models = 0;
    // slot 5 (0x1498d2708: inline/telescopic-sight textures) & copy in slot 7 (0x1498d2718: deferred UV-space textures,
    // also 0x14067e540) (read).
    uint64_t inline_and_uv_deferred = 0;
};
inline constexpr GameBudgets kSeriesXBudgets{0x185c00000, 0x73f00000, 0xf600000, 0xc800000, 0x4000000};
inline constexpr GameBudgets kSeriesSBudgets{0xf8900000, 0x40500000, 0x6000000, 0x6400000, 0x1000000};

// Maximum extra texture-eviction reserve RAGE may ramp under continuous latched page-pool pressure
// (strStreamingBudgets_UpdateReserveRamp 0x143e446e0 computes target_reserve = page_pool - slot10 over 1 s).
// Raising slot 10 from 0 to (page_pool - min(kMaxEvictionReserveBytes, page_pool/8)) caps the runaway ramp at <= 256
// MiB (vs full 6,236 MiB pool) while still giving RAGE enough headroom to clear fragmentation under genuine pressure.
inline constexpr uint64_t kMaxEvictionReserveBytes = 256ull << 20;
uint64_t reserve_ramp_floor_for_pool(uint64_t page_pool) noexcept;

// Scales all four category budgets (main, trim_and_bink, render_deps_and_models, inline_and_uv_deferred) from
// `page_pool`:
//   - page_pool <= Series S: Series S categories, optionally trimmed proportionally by `floor_squeeze_trim_bytes`
//     (capped at <= 512 MiB with safe per-category floors) when VRAM is squeezed below the 3,977 MiB Series S floor
//   - Series S < page_pool < Series X: linear interpolation between Series S and Series X (64 KiB aligned)
//   - page_pool >= Series X: slots 1/2/5/7 at Series X, main scaled proportionally above Series X (64 KiB aligned)
GameBudgets scale_category_budgets(uint64_t page_pool, uint64_t floor_squeeze_trim_bytes = 0) noexcept;

struct CardBudgets {
    GameBudgets budgets;
    uint64_t total_vram_bytes = 0;
    uint64_t boot_budget_bytes = 0;
    uint64_t derived_pool = 0; // boot page_pool chosen for the card (64 KiB aligned)
    bool derived = false;      // true when above the Series S floor
};

// Stock fixed holdings including Tier 1 pages (7,168 MiB) plus 1,024 MiB headroom for boot-to-runtime driver/WSI
// drift; extra_fixed_bytes adds configured heap and RT pool growth. The derived pool is floored at Series S's
// 3,977 MiB, the smallest the game ships with, and capped at Series X's 6,236 MiB. Below the floor the game deadlocks
// loading: its movie thread requests a frame plane from the same pool (0x143a15850 polls 0x144e7ac10 until the
// streamer places it) while the loading screen waits for the movie, and a pool full of world data never makes room
// (windowed runs at a ~1.6 GiB derived pool stalled 2 in 8; at the floor 0 in 8). A card short of the floor pages.
// Both static and live pools leave 7 GiB of XMem for other allocations, subject to the Series S floor.
// At or below 11 GiB of XMem both use that floor. Static derived_pool reports the raw VRAM calculation.
inline constexpr uint64_t kFixedCardBytes = 7168ull << 20, kCardMarginBytes = 1024ull << 20;
CardBudgets static_budgets_for_card(uint64_t budget_bytes, uint64_t extra_fixed_bytes,
                                    uint64_t title_budget_bytes) noexcept;

// With live control, VRAM sets the initial ceiling: 10 GiB on cards with >= 20 GiB, the Series X pool
// on cards with >= 10 GiB, otherwise the Series S pool. Scale all four categories from the XMem-limited
// pool. DynamicBudgetController can shrink the working set but cannot exceed that boot allocation.
CardBudgets boot_budgets_for_card(uint64_t total_vram_bytes, uint64_t boot_budget_bytes,
                                  uint64_t title_budget_bytes = 0x360000000ull) noexcept;

// Live VRAM telemetry sample fed into DynamicBudgetController::step() (reusing CardMemory::Ledger — zero extra Vulkan
// queries).
// Logging rule for the live page-pool size (memory.pool_steer): the first value, then a value at least `step` bytes
// away from the last one logged and at least `interval_ns` after it. A long squeezed session writes dozens of lines.
inline constexpr uint64_t kPoolLogStepBytes = 64ull << 20;
inline constexpr uint64_t kPoolLogIntervalNs = 1'000'000'000ull;
constexpr bool pool_log_due(uint64_t logged_bytes, uint64_t logged_ns, uint64_t current_bytes, uint64_t now_ns,
                            uint64_t step = kPoolLogStepBytes, uint64_t interval_ns = kPoolLogIntervalNs) noexcept {
    if (logged_bytes == 0)
        return current_bytes != 0;
    const uint64_t moved = current_bytes > logged_bytes ? current_bytes - logged_bytes : logged_bytes - current_bytes;
    return moved >= step && now_ns >= logged_ns && now_ns - logged_ns >= interval_ns;
}

struct LiveVramSample {
    uint64_t heap_usage = 0;                 // VK_EXT_memory_budget heapUsage
    uint64_t heap_budget = 0;                // VK_EXT_memory_budget heapBudget
    uint64_t card_bytes = 0;                 // CardMemory::Ledger::card_bytes
    uint64_t reserved_bytes = 0;             // CardMemory::Ledger::reserved_bytes
    uint64_t streaming_vram = 0;             // device_bytes[Streamed] + device_bytes[Pages]
    uint64_t reclaimable_streaming_vram = 0; // idle + free ArenaHeap & ImageHeap(Streamed) slack inside streaming_vram
    uint64_t paged_bytes = 0;                // CardMemory::Ledger::not_resident()
    uint64_t guest_used_bytes = 0;           // *mem_page_pool_used (0 if unbound)
    uint64_t gpu_mapped_bytes = 0;           // live GPU-mapped streaming-arena bytes (op=0 + op=2; 0 if unavailable)
    uint64_t live_op1_bytes = 0;             // directly measured live CPU-only op=1 bytes (0 VRAM cost)
    bool under_pressure = false;             // watch_card_locked pressure state
};

struct DynamicBudgetStats {
    bool enabled = false;
    uint64_t boot_pool_bytes = 0;
    uint64_t current_pool_bytes = 0;
    uint64_t min_pool_bytes = 0;
    uint64_t max_pool_bytes = 0;
    uint64_t live_updates = 0;
    uint64_t tighten_steps = 0;
    uint64_t expand_steps = 0;
    uint64_t tighten_ramps = 0;
    uint64_t expand_ramps = 0;
    uint64_t floor_squeezed_bytes = 0; // deficit below controller floor when squeezed past floor
    uint64_t squeeze_trim_bytes = 0;   // active floor-squeezed texture-category trim (<= 512 MiB)
    double vram_per_guest_byte = 1.0;
    double vram_per_gpu_mapped_byte = 1.0; // active_streaming_vram / gpu_mapped_bytes (decoupled from op=1)
    uint64_t live_op1_bytes = 0;           // latest effective CPU-only op=1 bytes (0 VRAM cost)
    bool has_gpu_mapped_ratio = false;
};

// Pure, deterministic live dynamic streaming-budget controller. Runs at ~100 ms cadence inside watch_card_locked()
// (and immediately when paged_bytes > 0) to keep the game's streaming working set comfortably inside live
// VK_EXT_memory_budget headroom before Tier 1 thrashing or driver paging occurs.
class DynamicBudgetController {
  public:
    static constexpr uint64_t kStepIntervalNs = 100'000'000ull;       // 100 ms
    static constexpr uint64_t kRecoveryCooldownNs = 3'000'000'000ull; // 3.0 s (full ceiling recovery)
    static constexpr uint64_t kExpandWindowNs = 10'000'000'000ull;    // 10.0 s min-budget window (partial expand)
    static constexpr size_t kExpandWindowBuckets = 10;                // 10 x 1 s sliding minimum buckets
    static constexpr uint64_t kMinMarginBytes = 512ull << 20;         // 512 MiB (matches Tier 1 target headroom)
    static constexpr uint64_t kMaxMarginBytes = 768ull << 20;         // 768 MiB
    static constexpr uint64_t kDeadbandBytes = 256ull << 20;       // 256 MiB tighten deadband (absorbs desktop jitter)
    static constexpr uint64_t kExpandDeadbandBytes = 384ull << 20; // 384 MiB expand hysteresis (prevents ratio wobble)
    static constexpr uint64_t kSettleMarginBytes = 64ull << 20;    // converge active ramps to center of deadband
    static constexpr uint64_t kTightenRateBytesPerSec = 512ull << 20;          // 512 MiB/s (proactive)
    static constexpr uint64_t kPressureTightenRateBytesPerSec = 1024ull << 20; // 1024 MiB/s (acute pressure)
    static constexpr uint64_t kExpandRateBytesPerSec = 256ull << 20;           // 256 MiB/s
    static constexpr uint64_t kMaxSqueezeTrimBytes = 512ull << 20;             // max category trim at floor
    static constexpr uint64_t kSqueezeTrimStepBytes = 32ull << 20;             // hysteresis step for category trim
    static constexpr uint64_t kSqueezeTrimRateBytesPerSec = 256ull << 20;      // 256 MiB/s trim ramp at floor
    static constexpr uint64_t kSqueezeRelaxRateBytesPerSec = 128ull << 20;     // 128 MiB/s relax ramp at floor
    // Never step below Series S's 3,977 MiB floor: below it the movie thread polls 0x144e7ac10 for a frame plane while
    // the loading screen waits on the movie, and a full pool never makes room (2/8 stalls at ~1.6 GiB vs 0/8 at floor).
    static constexpr uint64_t kPressureFloorBytes = kSeriesSBudgets.page_pool;
    // The floor the steps use: NATIV64_VKX_POOL_FLOOR_MB (read once, 2048 to 3977 MiB) for a card too small for
    // kPressureFloorBytes, at the loading-stall risk described above; kPressureFloorBytes when unset.
    static uint64_t pressure_floor_bytes() noexcept;
    static constexpr uint64_t kPagedStepUnderUsedBytes = 256ull << 20;
    static constexpr double kMinVramPerGuestByte = 0.55;
    static constexpr double kMaxVramPerGuestByte = 1.25;
    static constexpr double kMinVramPerGpuByte = 0.55;
    static constexpr double kMaxVramPerGpuByte = 2.00;

    void configure(uint64_t boot_pool_bytes, bool enable) noexcept;
    bool enabled() const noexcept { return enabled_; }
    DynamicBudgetStats stats() const noexcept;

    std::optional<GameBudgets> step(const LiveVramSample& sample, uint64_t now_ns) noexcept;
    // Pure side-effect-free check: returns true iff `step(sample, now_ns)` would tighten `current_pool_bytes_` below
    // its current value, allowing callers to release empty host slabs before lowering `mem_page_pool_budget`.
    bool would_tighten(const LiveVramSample& sample, uint64_t now_ns) const noexcept;
    // Direct response to a real vkAllocateMemory OOM: lowers current_pool_bytes_ immediately (bounded by
    // kPressureFloorBytes) and arms tighten cooldown without polluting EMA state or the 10 s expand_buckets_ minima.
    std::optional<GameBudgets> on_oom(uint64_t deficit_bytes, uint64_t now_ns) noexcept;

  private:
    enum class RampState : uint8_t { Idle, Tightening, Expanding };
    struct ExpandBucket {
        uint64_t sec = 0;
        uint64_t min_desired = 0;
        bool valid = false;
    };

    bool enabled_ = false;
    bool has_last_step_ = false;
    bool has_last_tighten_ = false;
    bool has_ratio_ = false;
    bool has_gpu_ratio_ = false;
    bool has_smoothed_ = false;
    bool has_smoothed_op1_ = false;
    bool ramping_tighten_ = false;
    bool ramping_expand_ = false;
    bool has_partial_expand_since_ = false;
    RampState ramp_state_ = RampState::Idle;
    uint64_t boot_pool_bytes_ = 0;
    uint64_t current_pool_bytes_ = 0;
    uint64_t min_pool_bytes_ = 0;
    uint64_t max_pool_bytes_ = 0;
    uint64_t last_step_ns_ = 0;
    uint64_t last_tighten_ns_ = 0;
    uint64_t partial_expand_since_ns_ = 0;
    uint64_t live_updates_ = 0;
    uint64_t tighten_steps_ = 0;
    uint64_t expand_steps_ = 0;
    uint64_t tighten_ramps_ = 0;
    uint64_t expand_ramps_ = 0;
    uint64_t floor_squeezed_bytes_ = 0;
    uint64_t squeeze_trim_bytes_ = 0;
    uint64_t live_op1_bytes_ = 0;
    double vram_per_guest_byte_ = 1.0;
    double vram_per_gpu_mapped_byte_ = 1.0;
    double smoothed_budget_ = 0.0;
    double smoothed_non_streaming_ = 0.0;
    double smoothed_op1_ = 0.0;
    ExpandBucket expand_buckets_[kExpandWindowBuckets]{};
};

// The figures the patched function stores (default: the Series S set). Set before the game runs; also updated by
// game_budgets_update_live().
void set_game_budgets(const GameBudgets& b);
GameBudgets game_budgets();

// Binds the guest's mem_page_pool_used global (0x1498d26d8) so the live controller can read guest streaming usage.
void game_budgets_set_used_ptr(const uint64_t* page_pool_used_ptr) noexcept;
bool game_budgets_has_used_ptr() noexcept;
uint64_t game_budgets_page_pool_used() noexcept;

// Stages (when memory.budgets_update_boundary is bound) or publishes (otherwise) all live budgets
// (page_pool, main, trim_and_bink, render_deps_and_models, inline_and_uv_deferred -> slots 5 & 7, and slot 10
// reserve-ramp floor) once game_budgets_applied() is true. Never lowers the decoupled model-admission ceiling.
// Returns false if not yet applied or page_pool == 0.
bool game_budgets_update_live(const GameBudgets& b) noexcept;

// The patch's host function: stores every value grcGpuHeap_SetMemoryBudgets stores, with this host's five plus the
// slot-10 reserve-ramp floor, and returns to its caller (MS ABI, entered by the jump at the function's start).
void* game_budgets_entry();
// Replaces strStreamingBudgets_GetCategory2Budget (0x145097530, sole callers 0x1401d8570 & 0x140432f30 -> 0x1403db330):
// returns the stable boot Category 2 model-admission ceiling independent of live VRAM mip cuts.
void* game_budgets_model_ceiling_entry();
uint64_t game_budgets_model_admission_ceiling() noexcept;

// Replaces grcTextureStreamer_UpdateFrame (0x1401b2b30): publishes pending live budget updates coherently under
// g_texStreamLock right before grcTextureStreamer_EvictOverBudget reads all category and page-pool limits.
struct GameBudgetUpdateBoundaryTargets {
    uint64_t reap_pending = 0;
    uint64_t published_pool_counts = 0;
    uint64_t update_groups = 0;
    uint64_t lock = 0;
    uint64_t evict_over_budget = 0;
    uint64_t build_request_batch = 0;
    uint64_t unlock = 0;
    uint64_t rotate_lanes = 0;
    uint64_t process = 0;
};
void* game_budgets_update_boundary_entry();
bool game_budgets_bind_update_boundary(const GameBudgetUpdateBoundaryTargets& targets, std::string& err) noexcept;
bool game_budgets_update_boundary_bound() noexcept;
bool game_budgets_has_pending_live_update() noexcept;
bool game_budgets_flush_live_updates_at_boundary() noexcept;

// Called once the jump is written at `function`: reads the targets of the function's twelve rip-relative stores from
// its code (left in place after the jump), plus slot 10 (0x1498d2730) when slots 0..9 are contiguous. False, with
// the reason, when a store is not where or what the patch pattern pins.
bool game_budgets_bind(uint64_t function, std::string& err);
// Whether the patched function has run (the game's figures are the host's).
bool game_budgets_applied();
// Tests: bind 12 target slots (or pass nullptr to clear) and set the applied flag; optional slot-10 reserve floor.
void game_budgets_bind_targets_for_test(uint64_t* targets_12, bool applied) noexcept;
void game_budgets_bind_reserve_floor_for_test(uint64_t* slot10_target) noexcept;
void game_budgets_reset_update_boundary_for_test() noexcept;

} // namespace host::gfx::memory
