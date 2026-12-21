// Exercise the real XMem budget check. Linux backs these frame IDs only on first touch.
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/alias_page_history.h"
#include "gfx/memory/card_memory.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/rt_pool_plan.h"
#include "gfx/rt_manager_internal.h"
#include "mem/xmem.h"
#include "vkx.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace host::gfx::memory;
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t page = host::mem::kPageSize;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "boot_pool_test: %s failed\n", what);
        std::exit(1);
    }
}

void set_last_error(uint32_t) {}

void reported_allocation() {
    // Issue #9: 16 GiB installed, less than 16 GiB visible to Linux. Use a representative
    // MemTotal that yields the logged title budget, not the test machine's RAM.
    VkxHostCallbacks host_callbacks{sizeof host_callbacks, set_last_error};
    check(vkx_init(&host_callbacks) == 0, "init");
    VkxMemConfig config{sizeof config, "11796", 0};
    check(vkx_mem_start(&config) == 0, "start XMem");
    VkxMemStats stats{sizeof stats};
    check(vkx_mem_stats(&stats) == 0 && stats.title_budget_bytes == host::mem::derive_title_budget_bytes(15892 * MiB),
          "auto title budget");
    using Alloc = int32_t(__attribute__((ms_abi)) *)(uint64_t, uint64_t*, uint64_t*);
    using Free = int32_t(__attribute__((ms_abi)) *)(uint64_t, const uint64_t*);
    auto alloc = reinterpret_cast<Alloc>(vkx_lookup_export("xmem.dll", "XMemAllocatePhysicalPages"));
    auto release = reinterpret_cast<Free>(vkx_lookup_export("xmem.dll", "XMemFreePhysicalPages"));
    check(alloc && release, "XMem exports");
    uint64_t used = 6471 * MiB / page;
    std::vector<uint64_t> prior(used);
    check(alloc(0x180, &used, prior.data()) && used == prior.size(), "prior allocations");
    const auto b = boot_budgets_for_card(16303 * MiB, 0, stats.title_budget_bytes).budgets;
    uint64_t count = b.page_pool / page;
    std::vector<uint64_t> pool(count);
    check(alloc(0x180, &count, pool.data()) && count == pool.size(), "admit entire streaming pool");
    check(b.page_pool == 4628 * MiB && b.main > kSeriesSBudgets.main && b.main < kSeriesXBudgets.main,
          "scale streaming categories with the pool");
    check(vkx_mem_stats(&stats) == 0 && stats.title_budget_bytes - stats.title_used_bytes == 697 * MiB,
          "remaining XMem budget");
    check(release(count, pool.data()) && release(used, prior.data()), "release frames");
    vkx_shutdown();
}

void tiers() {
    constexpr uint64_t tight = 11796 * MiB;
    constexpr uint64_t stock = host::mem::kSeriesXTitleBytes;
    const auto pool = [](uint64_t vram, uint64_t title) {
        return boot_budgets_for_card(vram, 0, title).budgets.page_pool;
    };
    check(pool(10 * GiB - 1, tight) == kSeriesSBudgets.page_pool, "small card floor");
    check(pool(10 * GiB, tight + page - 1) == 4628 * MiB, "10 GiB boundary and page alignment");
    check(pool(16 * GiB, 11 * GiB) == kSeriesSBudgets.page_pool, "low title budget floor");
    check(pool(16 * GiB, stock) == kSeriesXBudgets.page_pool, "stock title budget");
    check(pool(20 * GiB, tight) == 4628 * MiB, "large card with low RAM");
    check(pool(32 * GiB, 24 * GiB) == 10 * GiB, "large card with ample RAM");
    check(boot_budgets_for_card(0, 16 * GiB, tight).budgets.page_pool == 4628 * MiB, "unknown VRAM");
    const auto fallback = static_budgets_for_card(16 * GiB, 0, tight);
    check(fallback.budgets.page_pool == 4628 * MiB && fallback.budgets.main == kSeriesSBudgets.main,
          "static fallback caps the pool but keeps static categories");
    check(static_budgets_for_card(16 * GiB, 0, stock).budgets.page_pool == kSeriesXBudgets.page_pool,
          "static stock budget");
    check(static_budgets_for_card(8 * GiB, 0, tight).budgets.page_pool == kSeriesSBudgets.page_pool,
          "static small card floor");
}
void alias_history() {
    check(!Options{}.alias_history, "normal play does not allocate page history");
    constexpr uint64_t page = 0x40000;
    auto normal = alias_page_details(page, 2, 0, 7, nullptr);
    check(normal.find("history=off") != std::string::npos && normal.find("bind_submit_seq") == std::string::npos,
          "disabled history never reports invented events");
    AliasPageHistory h;
    check(alias_page_details(page, 0, 0, 1, &h).find("history=never_bound") != std::string::npos, "never mapped");
    h.record(0, 42, 5000000000ull);
    h.record(42, 42, 5000000001ull);
    h.record(42, 0, 5000000002ull);
    check(alias_page_details(page, 2, 0, 7, &h) ==
          "page=0x40000 bind_gen=2 current_frame=0 unmap_seq=7 history=unbind last_frame=42 "
          "bind_submit_seq=5000000000 clear_submit_seq=5000000002", "last bind and unbind, including 64-bit sequence");
    h.record(0, 71, 5000000003ull);
    h.record(71, 72, 5000000004ull);
    check(h.last == AliasPageHistory::Event::Replace && h.last_frame == 72 && h.clear_submit == h.bind_submit,
          "in-place replacement");
    h.record(72, 0, 5000000004ull, AliasPageHistory::Event::Rollback);
    check(alias_page_details(page, 5, 0, 8, &h).find("history=rollback last_frame=72") != std::string::npos,
          "failed map is not an ordinary unmap");
}
// Issue 31: vkx keeps a share of the driver's budget free for the driver's own allocations.
void driver_reserve() {
    using C = CardMemory;
    // RTX 5070 12 GB from the issue: budget 10,801 MiB keeps 384 MiB (the cap); a small budget keeps a sixteenth.
    check(C::driver_reserve_of(10801 * MiB, C::kDriverReserveCap) == 384 * MiB, "12 GB card keeps the cap");
    check(C::driver_reserve_of(4 * GiB, C::kDriverReserveCap) == 256 * MiB, "4 GiB budget keeps a sixteenth");
    check(C::driver_reserve_of(10801 * MiB, 0) == 0, "no cap keeps nothing");
    const C::HeapSample h = C::driver_sample(10764 * MiB, 10801 * MiB, C::kDriverReserveCap);
    check(h.valid && h.budget == 10417 * MiB && h.raw_budget() == 10801 * MiB, "sample budget less the reserve");
    check(!C::driver_sample(0, 0, C::kDriverReserveCap).valid, "no budget, no sample");
    // The issue's last steering line: 10,764 MiB in use is already inside the kept share.
    check(C::driver_reserve_crossed(h, 10764 * MiB, 0, 1), "usage inside the reserve crosses");
    check(!C::driver_reserve_crossed(h, 9000 * MiB, 0, 512 * MiB), "room under the reserve");
    check(C::driver_reserve_crossed(h, 9000 * MiB, 1000 * MiB, 512 * MiB), "reservations count");
    check(!C::driver_reserve_crossed(C::driver_sample(10764 * MiB, 10801 * MiB, 0), 10764 * MiB, 0, 16 * MiB),
          "no reserve never crosses");
    // Paging on a WDDM driver still starts past the driver's own budget.
    check(C::not_resident_of(h, 10500 * MiB, 0, /*usage_is_logical=*/true, true) == 0, "logical paging uses raw budget");
    // A real CardMemory reads the reserve into every pressure decision.
    C card;
    card.set_driver_reserve_cap(C::kDriverReserveCap);
    card.set_heap_probe_for_test([] { return std::pair{9000 * MiB, 10801 * MiB}; });
    const C::PressureState ps = card.pressure_state();
    check(ps.valid && ps.budget == 10417 * MiB && ps.available_bytes == 1417 * MiB, "pressure reads the kept budget");
    card.set_heap_probe_for_test([] { return std::pair{10200 * MiB, 10801 * MiB}; });
    check(card.pressure_state().under_pressure, "217 MiB under the kept budget is pressure");
    card.set_heap_probe_for_test({});
}
} // namespace

int main() {
    alias_history();
    driver_reserve();
    auto supports = [](uint64_t mib, bool host_twin, bool placed = true, bool fd = true) {
        return host::gfx::memory::GpuMemory::check_discrete_requirements(
            "fixture", placed, mib << 20, 12ull << 30, fd, true, host_twin).empty();
    };
    check(!supports(246, false) && supports(246, true) && supports(12288, false), "small BAR requires host twin");
    check(!supports(246, true, false) && !supports(246, true, true, false) && !supports(0, true) &&
          !supports(64, true), "small BAR requires placement, FD and space for renderer tables");
    using host::gfx::rt_detail::blas_vk_build_flags;
    for (bool fetch : {false, true}) {
        const auto initial = blas_vk_build_flags(3, fetch, true);
        check(initial == blas_vk_build_flags(3 | 0x20, fetch, true), "BLAS initial build and update agree");
        check((initial & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) &&
              !(initial & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR), "guarded dynamic BLAS");
        check(blas_vk_build_flags(3, fetch) == (initial | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR),
              "ordinary BLAS still compact");
        check(blas_vk_build_flags(2, fetch, true) == blas_vk_build_flags(2, fetch), "static BLAS unchanged");
    }
    // GFX_RT_UPDATABLE_PREF on an updatable BLAS: 0 forces fast build, 1 keeps the game's preference bits (0x4 fast
    // trace, 0x8 fast build, or neither), 2 forces fast trace. Static BLASes keep the game's bits in every mode.
    {
        constexpr VkBuildAccelerationStructureFlagsKHR kTrace = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        constexpr VkBuildAccelerationStructureFlagsKHR kBuild = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        const auto pref = [&](uint32_t flags, int mode) { return blas_vk_build_flags(flags, false, false, mode) & (kTrace | kBuild); };
        check(pref(1 | 0x4, 0) == kBuild, "updatable mode 0: fast build over the game's fast trace");
        check(pref(1, 0) == kBuild, "updatable mode 0: fast build with no game preference");
        check(pref(1 | 0x4, 1) == kTrace, "updatable mode 1: the game's fast trace kept");
        check(pref(1 | 0x8, 1) == kBuild, "updatable mode 1: the game's fast build kept");
        check(pref(1, 1) == 0, "updatable mode 1: no preference added");
        check(pref(1 | 0x8, 2) == kTrace, "updatable mode 2: fast trace over the game's fast build");
        for (int mode = 0; mode <= 2; ++mode) {
            check(pref(0x4, mode) == kTrace, "static BLAS keeps the game's fast trace");
            check(pref(0, mode) == 0, "static BLAS gets no preference");
        }
    }
    {
        // Issue 20: a host-visible RT buffer whose device-local allocation fails moves to system RAM.
        using host::gfx::rt_detail::rt_sysmem_fallback_type;
        VkPhysicalDeviceMemoryProperties mem{};
        const VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mem.memoryTypeCount = 5; // NVIDIA-like: 0 device, 1 host, 2 host coherent, 3 host cached, 4 ReBAR
        mem.memoryTypes[0].propertyFlags = dl;
        mem.memoryTypes[1].propertyFlags = 0;
        mem.memoryTypes[2].propertyFlags = hv;
        mem.memoryTypes[3].propertyFlags = hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        mem.memoryTypes[4].propertyFlags = dl | hv;
        check(rt_sysmem_fallback_type(mem, 0x1f, 4) == 2, "ReBAR failure falls back to host coherent RAM");
        check(rt_sysmem_fallback_type(mem, 0x18, 4) == 3, "fallback respects the buffer's allowed types");
        check(rt_sysmem_fallback_type(mem, 0x1f, 2) == UINT32_MAX, "no fallback from a system RAM type");
        check(rt_sysmem_fallback_type(mem, 0x11, 4) == UINT32_MAX, "no fallback when no host type is allowed");
        check(rt_sysmem_fallback_type(mem, 0x1f, 9) == UINT32_MAX, "out-of-range type has no fallback");
    }
    {
        // Issue 23: a refit named a meshlet IB whose 12-byte header the game had already cleared. Only an all-zero
        // header becomes an empty geometry; a partly zero header stays an error.
        using host::gfx::rage_meshlet_header_is_zero;
        check(rage_meshlet_header_is_zero(0, 0, 0), "cleared meshlet IB header is zero");
        check(!rage_meshlet_header_is_zero(0x20000, 0, 0) && !rage_meshlet_header_is_zero(0, 1, 0) &&
              !rage_meshlet_header_is_zero(0, 0, 1) && !rage_meshlet_header_is_zero(5, 1802, 900),
              "partly zero or valid meshlet IB header is not zero");
        // Issue 17: an unbound streaming page is tolerated only on a refit.
        using host::gfx::RageMeshletIbInfo;
        using host::gfx::rage_meshlet_ib_build_empty;
        RageMeshletIbInfo zero{}, unbound{}, payload{}, other{};
        zero.zero_header = true;
        unbound.unbound_alias = true;
        payload.unbound_payload = true;
        check(rage_meshlet_ib_build_empty(zero, false) && rage_meshlet_ib_build_empty(zero, true),
              "zeroed header builds empty on any build");
        check(rage_meshlet_ib_build_empty(unbound, true) && !rage_meshlet_ib_build_empty(unbound, false),
              "unbound page builds empty only on a refit");
        // Issue 23 on 1.7.0: a stale header whose payload crosses an unbound page, on the same refit.
        check(rage_meshlet_ib_build_empty(payload, true) && !rage_meshlet_ib_build_empty(payload, false),
              "payload on an unbound page builds empty only on a refit");
        // Issue 17 on 1.7.5: a header of garbage on a bound page (a payload far past its range).
        RageMeshletIbInfo garbage{};
        garbage.implausible_header = true;
        check(rage_meshlet_ib_build_empty(garbage, true) && !rage_meshlet_ib_build_empty(garbage, false),
              "an impossible header builds empty only on a refit");
        check(!rage_meshlet_ib_build_empty(other, true), "other probe failures still stop");
    }
    {
        using namespace host::gfx;
        const RtPlanInput items[] = {{1, false, true, 6, 6, 4096, 256, 1}, {2, false, true, 8, 8, 4096, 256, 1}};
        const RtPlanAsyncOverlapWindow base[] = {{8, 8, 10}}, extended[] = {{8, 8, 10, 6}};
        auto a = plan_rt_pool(items, 1, 1, {}, base);
        auto b = plan_rt_pool(items, 1, 1, {}, extended);
        check(verify_rt_pool_plan(items, a, 1, nullptr, {}, base) && a.total_planned_bytes == 4096, "forward reuse");
        check(!verify_rt_pool_plan(items, a, 1, nullptr, {}, extended), "backward conflict is rejected");
        check(verify_rt_pool_plan(items, b, 1, nullptr, {}, extended) && b.total_planned_bytes == 8192, "extended separation");
        // The diagnosis switch: two targets whose lifetimes would let them share 4 KiB each get their own memory.
        RtPlanInput alone[] = {items[0], items[1]};
        check(plan_rt_pool(alone, 1, 1).total_shared_pairs == 1, "disjoint lifetimes share");
        rt_plan_no_sharing(alone);
        auto c = plan_rt_pool(alone, 1, 1);
        check(verify_rt_pool_plan(alone, c, 1) && c.dedicated_count == 2 && c.total_shared_pairs == 0 &&
                  !c.placements[0].shares_memory && !c.placements[1].shares_memory,
              "no sharing when the pool switch is on");
        // Backward windows take sharing away from the base plan and move nothing else.
        auto d = rt_plan_remove_sharing(items, a, {}, extended);
        check(verify_rt_pool_plan(items, d, 1, nullptr, {}, extended) && verify_rt_pool_plan(items, d, 1, nullptr, {}, base) &&
                  rt_plan_sharing_subset(a, d) && d.total_shared_pairs == 0 && d.dedicated_count == 1,
              "backward windows only remove sharing");
    }
    {
        // A re-plan under extra windows packs the pool again and can share pairs the base plan kept apart (run
        // HTNiQE: 428 -> 458 aliased images). rt_plan_remove_sharing never does, and its plan verifies under both.
        using namespace host::gfx;
        const RtPlanAsyncOverlapWindow base[] = {{8, 9, 14}, {20, 21, 26}};
        const RtPlanAsyncOverlapWindow extended[] = {{8, 9, 14, 2}, {20, 21, 26, 15}};
        uint64_t rng = 0x9e3779b97f4a7c15ull;
        auto next = [&](uint32_t mod) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return uint32_t((rng >> 33) % mod);
        };
        auto new_pairs = [](const RtPlanResult& from, const RtPlanResult& to) {
            size_t extra = 0;
            for (size_t i = 0; i < to.placements.size(); ++i)
                for (size_t j : to.placements[i].alias_input_indices) {
                    const auto& f = from.placements[i].alias_input_indices;
                    extra += std::find(f.begin(), f.end(), j) == f.end();
                }
            return extra;
        };
        size_t naive_new = 0, moved_total = 0;
        for (int round = 0; round < 400; ++round) {
            std::vector<RtPlanInput> in;
            const uint32_t count = 4 + next(12);
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t first = next(30);
                const uint32_t len = next(6);
                in.push_back({k + 1, next(4) == 0, true, first, first + len, uint64_t(1 + next(8)) * 4096, 256, 1});
            }
            const auto plan = plan_rt_pool(in, 1, 1, {}, base);
            check(verify_rt_pool_plan(in, plan, 1, nullptr, {}, base), "random base plan verifies");
            naive_new += new_pairs(plan, plan_rt_pool(in, 1, 1, {}, extended));
            size_t moved = 0;
            const auto sub = rt_plan_remove_sharing(in, plan, {}, extended, &moved);
            moved_total += moved;
            const char* why = nullptr;
            check(verify_rt_pool_plan(in, sub, 1, &why, {}, extended), why ? why : "subset plan verifies (extended)");
            check(verify_rt_pool_plan(in, sub, 1, &why, {}, base), why ? why : "subset plan verifies (base)");
            check(rt_plan_sharing_subset(plan, sub) && new_pairs(plan, sub) == 0, "subset plan shares nothing new");
            check(sub.total_shared_pairs <= plan.total_shared_pairs &&
                      sub.aliased_image_count <= plan.aliased_image_count,
                  "subset plan aliases no more");
        }
        std::fprintf(stderr, "boot_pool_test: backward windows: naive re-plan new pairs %zu, inputs moved %zu\n",
                     naive_new, moved_total);
        check(naive_new > 0, "a naive re-plan adds pairs (the case this guards)");
        check(moved_total > 0, "the extended windows forbid some base sharing");
    }
    {
        // Run WZuvcR, the Radeon bottom-centre tile: the 3840x2160 RGBA8 interface target [133..191] shared its first
        // bytes with the 64x64 and 32x32 R32G32B32A32_UINT compute targets of phases [1..2]. On a frame where a
        // faded-out HUD element was not drawn again, the blended draw at 0xbb read their texels. A postfx target
        // [0x9c..0xa4] and a scene target [0x28..0x40] stay free to share with the early ones.
        using namespace host::gfx;
        const RtPlanInput run[] = {
            {1787, false, true, 133, 191, 3840ull * 2160 * 4, 65536, 1},
            {1399, false, true, 1, 2, 64ull * 64 * 16, 65536, 1},
            {1392, false, true, 1, 2, 32ull * 32 * 16, 65536, 1},
            {2000, false, true, 0x9c, 0xa4, 1920ull * 1080 * 8, 65536, 1},
            {2001, false, true, 0x28, 0x40, 1920ull * 1080 * 8, 65536, 1},
        };
        auto plan = plan_rt_pool(run, 1, 1, kTitleViSubSchedules);
        const char* why = nullptr;
        check(verify_rt_pool_plan(run, plan, 1, &why, kTitleViSubSchedules), why ? why : "carried plan verifies");
        check(!plan.placements[0].shares_memory && plan.placements[0].alias_input_indices.empty(),
              "the interface target keeps its bytes across frames");
        check(plan.total_shared_pairs > 0, "targets that are not carried still share");
        // The same schedule without the rule reproduces the run's pair, and the verifier now refuses that plan.
        const RtPlanSubSchedule pause_only[] = {{0x87u, kTitleViPauseActiveRanges}};
        auto old_plan = plan_rt_pool(run, 1, 1, pause_only);
        bool pair = false;
        for (size_t b : old_plan.placements[0].alias_input_indices)
            pair |= b == 1 || b == 2;
        check(pair, "without the rule the interface target shares with the [1..2] compute targets");
        check(!verify_rt_pool_plan(run, old_plan, 1, nullptr, kTitleViSubSchedules), "verify refuses that sharing");
    }
    {
        // The bisecting filter of the pool switch: only the selected items lose their sharing.
        using namespace host::gfx;
        const RtPlanInput items[] = {
            {1, false, true, 0x10, 0x20, 4096, 256, 1}, {2, false, true, 0x30, 0x40, 4096, 256, 1},
            {3, true, true, 0x50, 0x60, 4096, 4096, 1}, {4, false, true, 0x90, 0xa0, 4096, 256, 1}};
        check(RtPlanIsolate::decode(0).kind == RtPlanIsolateKind::All &&
                  RtPlanIsolate::decode(0x12345678u).kind == RtPlanIsolateKind::All,
              "an untagged word selects the whole pool");
        check(RtPlanIsolate::decode(RtPlanIsolate::encode(RtPlanIsolateKind(9), 0, 1)).kind == RtPlanIsolateKind::All,
              "an unknown kind selects the whole pool");
        auto selected = [&](RtPlanIsolateKind k, uint32_t lo, uint32_t hi) {
            RtPlanInput copy[4] = {items[0], items[1], items[2], items[3]};
            const auto f = RtPlanIsolate::decode(RtPlanIsolate::encode(k, lo, hi));
            rt_plan_no_sharing(copy, f);
            unsigned mask = 0;
            for (unsigned i = 0; i < 4; ++i)
                mask |= copy[i].has_lifetime ? 0u : 1u << i;
            return mask;
        };
        check(selected(RtPlanIsolateKind::Index, 1, 2) == 0b0110, "index range, inclusive");
        check(selected(RtPlanIsolateKind::Phase, 0x87, 0xff) == 0b1000, "phase range meets lifetimes");
        check(selected(RtPlanIsolateKind::Buffers, 0, 0) == 0b0100, "buffers");
        check(selected(RtPlanIsolateKind::Images, 0, 0) == 0b1011, "images");
        check(selected(RtPlanIsolateKind::All, 0, 0) == 0b1111, "all");
        RtPlanInput copy[4] = {items[0], items[1], items[2], items[3]};
        rt_plan_no_sharing(copy, RtPlanIsolate::decode(RtPlanIsolate::encode(RtPlanIsolateKind::Index, 3, 3)));
        auto p = plan_rt_pool(copy, 1, 1);
        check(verify_rt_pool_plan(copy, p, 1) && !p.placements[3].shares_memory && p.placements[0].shares_memory,
              "an isolated item shares nothing, the rest still share");
    }
    {
        // The tile's run 166..207 of pool 0, found by its anchors. Every item is a 4 KiB image; items outside
        // the run whose lifetimes miss the run's share with them unless the run keeps apart.
        using namespace host::gfx;
        std::vector<RtPlanInput> pool(220);
        for (size_t i = 0; i < pool.size(); ++i)
            pool[i] = {i, false, true, uint32_t(i % 2 ? 1 : 3), uint32_t(i % 2 ? 2 : 4), 4096, 1, 1};
        for (const RtPlanAnchor& a : kTitleViTileAnchors) {
            pool[a.index].first_phase = a.first_phase;
            pool[a.index].last_phase = a.last_phase;
        }
        pool[210] = {210, false, true, 10, 11, 4096, 1, 1};  // outside the run, disjoint from the anchors
        auto before = plan_rt_pool(pool, 1, 1);
        check(before.placements[204].shares_memory, "an anchor shares memory in the ordinary plan");
        const char* why = nullptr;
        auto taken = pool;
        check(rt_plan_keep_apart(taken, kTitleViKeepApart, &why) == 42, "the run 166..207 is taken");
        auto p = plan_rt_pool(taken, 1, 1);
        bool apart = true;
        for (size_t i = 166; i <= 207; ++i)
            apart = apart && !p.placements[i].shares_memory;
        check(verify_rt_pool_plan(taken, p, 1) && apart, "items of the run share nothing");
        check(p.placements[210].shares_memory, "items outside the run still share");
        auto moved = pool;
        moved[204].first_phase = 67;
        check(rt_plan_keep_apart(moved, kTitleViKeepApart, &why) == 0 && moved[180].has_lifetime && why,
              "a different registration order leaves the plan alone");
        // Two targets registered before the run: every anchor two places later. The run moves with them.
        std::vector<RtPlanInput> shifted(pool.size() + 2);
        for (size_t i = 0; i < shifted.size(); ++i)
            shifted[i] = {i, false, true, uint32_t(i % 2 ? 1 : 3), uint32_t(i % 2 ? 2 : 4), 4096, 1, 1};
        for (const RtPlanAnchor& a : kTitleViTileAnchors) {
            shifted[a.index + 2].first_phase = a.first_phase;
            shifted[a.index + 2].last_phase = a.last_phase;
        }
        check(rt_plan_find_anchor(shifted, kTitleViTileAnchors[0]) == 168, "an anchor is found where it moved");
        auto split = shifted;
        int shift = 0;
        check(rt_plan_keep_apart(shifted, kTitleViKeepApart, &why, &shift) == 42 && shift == 2 &&
                  !shifted[168].has_lifetime && !shifted[209].has_lifetime && shifted[167].has_lifetime &&
                  shifted[210].has_lifetime,
              "the run is found two places later and taken there");
        // Anchors moved by different amounts: no single shift, the plan is left alone.
        std::swap(split[206 + 2], split[206 + 3]);
        split[206 + 3].first_phase = 70;
        split[206 + 3].last_phase = 70;
        split[206 + 2].first_phase = 1;
        split[206 + 2].last_phase = 2;
        check(rt_plan_keep_apart(split, kTitleViKeepApart, &why) == 0 && split[180].has_lifetime,
              "anchors moved by different amounts leave the plan alone");
        std::vector<RtPlanInput> short_pool(pool.begin(), pool.begin() + 100);
        check(rt_plan_keep_apart(short_pool, kTitleViKeepApart, &why) == 0, "a smaller pool is left alone");
    }
    {
        // Pool 0's PostFX images starting at phase 0x94 keep dedicated memory; a buffer with the same first phase and
        // images starting at other phases still share (from a player's RTX 3080 patch).
        using namespace host::gfx;
        RtPlanInput run[] = {
            {1544, false, true, 0x94, 0xA4, 4915200, 65536, 1}, // PostFX image alive [0x94..0xA4]
            {1543, false, true, 0x94, 0x95, 737280, 65536, 1},  // PostFX image alive [0x94..0x95]
            {1545, true, true, 0x94, 0xA4, 65536, 4096, 1},     // a buffer: not marked
            {1535, false, true, 0x10, 0x20, 4915200, 65536, 1}, // an early image, disjoint
            {1536, false, true, 0x9C, 0xA4, 4915200, 65536, 1}, // another PostFX first phase
        };
        auto before = plan_rt_pool(run, 1, 1);
        check(before.placements[0].shares_memory, "the [0x94..0xA4] image shares in the ordinary plan");
        uint64_t bytes = 0;
        check(rt_plan_no_share_first_phase(run, kTitleViCrossFramePostFxFirstPhase, &bytes) == 2 &&
                  bytes == 4915200 + 737280,
              "exactly the two phase-0x94 images are marked, with their bytes");
        auto after = plan_rt_pool(run, 1, 1);
        const char* why = nullptr;
        check(verify_rt_pool_plan(run, after, 1, &why), why ? why : "the no_share plan verifies");
        check(after.placements[0].dedicated && !after.placements[0].shares_memory && after.placements[1].dedicated &&
                  !after.placements[1].shares_memory,
              "the phase-0x94 images are dedicated and share nothing");
        check(after.placements[3].shares_memory && after.placements[4].shares_memory, "the others still share");
        check(!verify_rt_pool_plan(run, before, 1), "the verifier refuses a plan that shares a no_share item");
    }
    {
        // Ray tracing pool overlap: explicit values win; Auto is on with a 16 GB card, off with 12 GB.
        using host::gfx::rt_pool_overlap_enabled;
        constexpr uint64_t MiB = 1ull << 20;
        check(rt_pool_overlap_enabled("1", 8192 * MiB) && !rt_pool_overlap_enabled("0", 32768 * MiB),
              "pool overlap: on and off win over the card");
        check(!rt_pool_overlap_enabled(nullptr, 32768 * MiB) && !rt_pool_overlap_enabled("", 32768 * MiB),
              "pool overlap: unset stays off");
        check(rt_pool_overlap_enabled("auto", 32607 * MiB) && rt_pool_overlap_enabled("auto", 16376 * MiB) &&
                  rt_pool_overlap_enabled("auto", 15800 * MiB),
              "pool overlap: auto on 32 GB and 16 GB heaps");
        check(!rt_pool_overlap_enabled("auto", 12282 * MiB) && !rt_pool_overlap_enabled("auto", 12288 * MiB) &&
                  !rt_pool_overlap_enabled("auto", 8192 * MiB),
              "pool overlap: auto off on 12 GB and 8 GB heaps");
        check(!rt_pool_overlap_enabled("autox", 32768 * MiB), "pool overlap: only the exact word auto");
    }
    reported_allocation();
    tiers();
    std::puts("boot_pool_test: ok");
}
