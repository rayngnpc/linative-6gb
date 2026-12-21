// Ported from the shared port's host/app/tests/test_game_events_slot2_demand.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Host-owned slot 2 allocator (slot2_demand.h) checks for app_game_events_test.

#include "test_game_events_internal.h"

#include <set>

namespace fs = std::filesystem;
using game_events_test::read_file;
using host::test::report;

// ---- Host-owned slot 2 allocator (slot2_demand.h): drives Slot2Arena and grcGpuHeap_CreatePool2Subheap directly over
// synthetic 0xa0-byte guest sysMemPool2Allocator structs, verifying chunked demand backing, CPU-only segregation,
// sub-heap lifecycle (destroy-before-free + Pool 0 record reclamation), non-demand flat mode, guest-field mirroring
// ([self+0x58] / [self+0x60]), and GetFragmentationPercent safety.
namespace {

constexpr uint64_t kMiB = 1ull << 20, kChunk = 64 * kMiB;

// A guest sysMemPool2Allocator object (0x145b1a7d0): vtable +0x00, base +0x20, storage +0x28, capacity +0x30, extent
// state at +0x38 (records +0x40, spare_head +0x4c, allocated_bytes +0x58, end_offset +0x60, high_bytes +0x70).
struct GuestAllocator {
    alignas(16) uint8_t bytes[0xa0] = {};
    uint32_t spare_records[20] = {}; // sentinel spare-record chain for slot 6 AssertHasSpareRecords (0x14221a690)
    bool registered = false;
    void init(uint64_t base, uint64_t capacity) {
        std::memset(bytes, 0, sizeof bytes);
        std::memset(spare_records, 0, sizeof spare_records);
        registered = false;
        // Simulate sysMemExtentAllocator_Init: spare_head = 2, records[2].link = 3 (5 u32s per 0x14-byte record).
        spare_records[2 * 5 + 2] = 3u;
        *reinterpret_cast<uint64_t*>(bytes + 0x20) = base;
        *reinterpret_cast<uint64_t*>(bytes + 0x30) = capacity;
        *reinterpret_cast<uint64_t*>(bytes + 0x40) = reinterpret_cast<uint64_t>(spare_records);
        *reinterpret_cast<uint32_t*>(bytes + 0x4c) = 2u;
        *reinterpret_cast<uint64_t*>(bytes + 0x58) = 0;
        *reinterpret_cast<uint64_t*>(bytes + 0x60) = capacity;
    }
    uint64_t base() const { return *reinterpret_cast<const uint64_t*>(bytes + 0x20); }
    uint64_t capacity() const { return *reinterpret_cast<const uint64_t*>(bytes + 0x30); }
    uint64_t mem_used() const { return *reinterpret_cast<const uint64_t*>(bytes + 0x58); }   // slot 12 (0x1450e4f70)
    uint64_t end_offset() const { return *reinterpret_cast<const uint64_t*>(bytes + 0x60); } // [self+0x60]
    uint64_t mem_available() const { return end_offset() - mem_used(); }                     // slot 14 (0x14078aff0)
    bool spare_records_intact() const {
        const uint32_t head = *reinterpret_cast<const uint32_t*>(bytes + 0x4c);
        const uint64_t recs = *reinterpret_cast<const uint64_t*>(bytes + 0x40);
        return head == 2u && recs == reinterpret_cast<uint64_t>(spare_records) &&
               (spare_records[2 * 5 + 2] & 0x3ffffffu) == 3u;
    }
};

using HookAlloc = uint64_t(__attribute__((ms_abi)) *)(void*, uint64_t, uint64_t);
using HookFree = void(__attribute__((ms_abi)) *)(void*, uint64_t);
using HookGetSize = uint64_t(__attribute__((ms_abi)) *)(void*, uint64_t);
using HookLargestFree = uint64_t(__attribute__((ms_abi)) *)(void*);
using HookCreateSubheap = void(__attribute__((ms_abi)) *)(uint64_t);
GuestAllocator g_root;
HookAlloc g_hook_low = nullptr;
HookFree g_hook_free = nullptr;
HookCreateSubheap g_hook_create_subheap = nullptr;

// Faithful synthetic environment for grcGpuHeap_CreatePool2Subheap (0x145b1a6e0), gfxBvh_FreeOutput (0x140bfafb0),
// Pool 0 allocator (vtable slot 2 free), and sysMemPool2Allocator (vtable slot 8 deleting dtor).
struct SubheapTestEnv {
    uint64_t current_bytes = 0; // g_GfxPool2SubheapCurrentBytes (0x14a943970)
    uint64_t carve_va = 0;      // g_GfxPool2SubheapCarve (0x1475a47e8)
    void* subheap = nullptr;    // gfx_pool2_subheap (0x148420808)
    void* records = nullptr;    // g_GfxPool2SubheapRecords (0x1475a47f0)

    void* pool0_vtable[3] = {};
    void* pool0_obj = nullptr; // points to pool0_vtable (vtable ptr at +0x00)
    void* subheap_vtable[9] = {};

    std::set<void*> live_records;
    std::set<GuestAllocator*> live_subheaps;
    std::vector<std::string> events;
    size_t pool0_allocs = 0;
    size_t pool0_frees = 0;
    size_t pool0_errors = 0;
    size_t unregisters = 0;
    size_t dtors = 0;
    size_t misrouted_frees = 0;
    uint64_t last_pool0_size = 0;
    uint64_t last_pool0_align = 0;
    uint64_t last_thunk_size = 0;
    uint64_t last_thunk_align = 0;
    uint32_t last_ctor_records = 0;

    void reset();
    void clear_allocations() {
        for (void* p : live_records)
            std::free(p);
        live_records.clear();
        for (GuestAllocator* a : live_subheaps)
            delete a;
        live_subheaps.clear();
    }
    GuestAllocator* current_sub() const { return static_cast<GuestAllocator*>(subheap); }
    // Models gfxPipelineRecords_ReleaseAll (0x142483969..0x14248399d) clean shutdown teardown.
    void release_all();
} g_sub_env;

__attribute__((ms_abi)) void model_pool0_free_slot(void* pool, void* ptr) {
    if (pool != &g_sub_env.pool0_obj || !ptr) {
        ++g_sub_env.pool0_errors;
        return;
    }
    if (g_sub_env.live_records.erase(ptr) == 0) {
        ++g_sub_env.pool0_errors;
        return;
    }
    std::free(ptr);
    ++g_sub_env.pool0_frees;
    g_sub_env.events.push_back("pool0_free");
}

__attribute__((ms_abi)) void* model_subheap_deleting_dtor(void* self, uint32_t delete_flag) {
    g_sub_env.events.push_back(g_sub_env.subheap == nullptr ? "dtor(global_null=1)" : "dtor(global_null=0)");
    ++g_sub_env.dtors;
    auto* obj = static_cast<GuestAllocator*>(self);
    if (delete_flag != 0 && g_sub_env.live_subheaps.erase(obj) != 0)
        delete obj;
    return self;
}

__attribute__((ms_abi)) void* model_get_pool(uint8_t alloc_idx, uint8_t pool_idx) {
    if (alloc_idx != 0)
        return nullptr;
    if (pool_idx == 0)
        return &g_sub_env.pool0_obj;
    if (pool_idx == 2)
        return g_root.bytes;
    return nullptr;
}

__attribute__((ms_abi)) void* model_pool_alloc(void* pool, uint64_t size, uint64_t align) {
    if (pool != &g_sub_env.pool0_obj) {
        ++g_sub_env.pool0_errors;
        return nullptr;
    }
    g_sub_env.last_pool0_size = size;
    g_sub_env.last_pool0_align = align;
    void* p = std::malloc(static_cast<size_t>(size ? size : 1));
    g_sub_env.live_records.insert(p);
    ++g_sub_env.pool0_allocs;
    g_sub_env.events.push_back("pool0_alloc");
    return p;
}

__attribute__((ms_abi)) void* model_alloc_thunk(uint64_t size, uint64_t align) {
    g_sub_env.last_thunk_size = size;
    g_sub_env.last_thunk_align = align;
    auto* obj = new GuestAllocator();
    g_sub_env.live_subheaps.insert(obj);
    g_sub_env.events.push_back("alloc_thunk");
    return obj;
}

__attribute__((ms_abi)) void* model_subheap_ctor(void* self, uint64_t capacity, uint64_t base, uint32_t record_count,
                                                 void* records) {
    auto* obj = static_cast<GuestAllocator*>(self);
    obj->init(base, capacity);
    *reinterpret_cast<void**>(obj->bytes) = g_sub_env.subheap_vtable;
    *reinterpret_cast<uint64_t*>(obj->bytes + 0x28) = reinterpret_cast<uint64_t>(records);
    obj->registered = true;
    g_sub_env.last_ctor_records = record_count;
    g_sub_env.events.push_back("ctor");
    return self;
}

__attribute__((ms_abi)) uint8_t model_is_registered(void* alloc) {
    auto* obj = static_cast<GuestAllocator*>(alloc);
    return (obj && obj->registered) ? 1u : 0u;
}

__attribute__((ms_abi)) void model_unregister(void* alloc) {
    auto* obj = static_cast<GuestAllocator*>(alloc);
    if (obj)
        obj->registered = false;
    ++g_sub_env.unregisters;
    g_sub_env.events.push_back("unregister");
}

// Faithfully implements gfxBvh_FreeOutput (0x140bfafb0): if *gfx_pool2_subheap is non-null and owns `va`
// ([base, base + capacity)), routes to subheap instead of root mem_pool2_allocator (reproducing the exact stock bug
// if grcGpuHeap_CreatePool2Subheap ever failed to destroy & null gfx_pool2_subheap first!).
__attribute__((ms_abi)) void model_free_output(uint64_t va) {
    if (!va)
        return;
    if (g_sub_env.subheap != nullptr) {
        auto* sub = static_cast<GuestAllocator*>(g_sub_env.subheap);
        const uint64_t sb = sub->base();
        const uint64_t sc = sub->capacity();
        if (va >= sb && va < sb + sc) {
            ++g_sub_env.misrouted_frees;
            g_sub_env.events.push_back("free_output_misrouted_to_subheap");
            g_hook_free(sub->bytes, va);
            return;
        }
    }
    g_sub_env.events.push_back("free_output_to_root");
    g_hook_free(g_root.bytes, va);
}

void SubheapTestEnv::reset() {
    clear_allocations();
    current_bytes = 0;
    carve_va = 0;
    subheap = nullptr;
    records = nullptr;
    std::memset(pool0_vtable, 0, sizeof pool0_vtable);
    pool0_vtable[2] = reinterpret_cast<void*>(&model_pool0_free_slot);
    pool0_obj = pool0_vtable;
    std::memset(subheap_vtable, 0, sizeof subheap_vtable);
    subheap_vtable[8] = reinterpret_cast<void*>(&model_subheap_deleting_dtor);
    events.clear();
    pool0_allocs = pool0_frees = pool0_errors = unregisters = dtors = misrouted_frees = 0;
    last_pool0_size = last_pool0_align = last_thunk_size = last_thunk_align = 0;
    last_ctor_records = 0;
}

void SubheapTestEnv::release_all() {
    if (void* old_sub = subheap) {
        subheap = nullptr;
        if (model_is_registered(old_sub))
            model_unregister(old_sub);
        model_subheap_deleting_dtor(old_sub, 1u);
    }
    if (void* old_rec = records) {
        records = nullptr;
        model_pool0_free_slot(&pool0_obj, old_rec);
    }
    if (const uint64_t old_carve = carve_va) {
        carve_va = 0;
        model_free_output(old_carve);
    }
    current_bytes = 0;
}

void fill_subheap_game(host::app::Slot2DemandGameForTest& game) {
    game.current_bytes = reinterpret_cast<uint64_t>(&g_sub_env.current_bytes);
    game.subheap_carve_va = reinterpret_cast<uint64_t>(&g_sub_env.carve_va);
    game.subheap = reinterpret_cast<uint64_t>(&g_sub_env.subheap);
    game.subheap_records = reinterpret_cast<uint64_t>(&g_sub_env.records);
    game.get_pool = reinterpret_cast<uint64_t>(&model_get_pool);
    game.pool_alloc = reinterpret_cast<uint64_t>(&model_pool_alloc);
    game.alloc_thunk = reinterpret_cast<uint64_t>(&model_alloc_thunk);
    game.subheap_ctor = reinterpret_cast<uint64_t>(&model_subheap_ctor);
    game.free_output = reinterpret_cast<uint64_t>(&model_free_output);
    game.is_registered = reinterpret_cast<uint64_t>(&model_is_registered);
    game.unregister = reinterpret_cast<uint64_t>(&model_unregister);
}

__attribute__((ms_abi)) uint64_t model_pipeline_cache_alloc(uint64_t size, uint64_t align) {
    return g_hook_low(g_root.bytes, size, align);
}
__attribute__((ms_abi)) uint64_t model_alloc_resource_mem(uint8_t mem_kind, uint8_t pool_selector, uint64_t size,
                                                          uint64_t align) {
    if (size == 0)
        return 0;
    if ((mem_kind & 1) && align < 0x81) {
        size = (size + 0x7full) & ~0x7full;
        align = 0x80;
    }
    if (pool_selector >= 2)
        return 0x550000000000ull; // synthetic Pool 0 address (outside Slot 2)
    return g_hook_low(g_root.bytes, size, align);
}
extern "C" __attribute__((ms_abi)) uint64_t host_slot2_on_pipeline_cache_alloc(uint64_t size, uint64_t align);
extern "C" __attribute__((ms_abi)) uint64_t host_slot2_on_texture_alloc(uint8_t mem_kind, uint8_t pool_selector,
                                                                        uint64_t size, uint64_t align);
extern "C" __attribute__((ms_abi)) uint64_t host_slot2_on_shadow_alias_alloc(uint64_t size, uint64_t align);

struct Backing {
    bool demand = true;
    uint64_t base = 0, bytes = 0;
    std::vector<std::pair<uint64_t, uint64_t>> commits;
    std::vector<uint64_t> releases;
    std::map<uint64_t, uint64_t> live; // span va -> bytes
    std::vector<std::pair<uint64_t, uint64_t>> cpu_only_commits;
    std::vector<uint64_t> cpu_only_releases;
    std::map<uint64_t, uint64_t> cpu_only_live;
    bool overlap = false;
} g_backing;

void slot2_demand_checks(const fs::path& patch_dir, const fs::path& game_exe) {
    vkx_test::skipped("slot2_demand_patches_bind_with_their_targets_on_game_image", "binds against the title's exe (vkx_check does)");

    // Drive host Slot2Arena directly: a heap of 16 chunks (1 GiB) at a fake address (hooks never touch heap bytes).
    using host::app::slot2_demand_alloc_high_entry;
    using host::app::slot2_demand_alloc_low_entry;
    using host::app::slot2_demand_create_subheap_entry;
    using host::app::slot2_demand_free_entry;
    using host::app::slot2_demand_get_size_entry;
    using host::app::slot2_demand_largest_free_entry;
    g_hook_low = reinterpret_cast<HookAlloc>(slot2_demand_alloc_low_entry());
    const auto hook_high = reinterpret_cast<HookAlloc>(slot2_demand_alloc_high_entry());
    g_hook_free = reinterpret_cast<HookFree>(slot2_demand_free_entry());
    const auto hook_free = g_hook_free;
    const auto hook_get_size = reinterpret_cast<HookGetSize>(slot2_demand_get_size_entry());
    const auto hook_largest_free = reinterpret_cast<HookLargestFree>(slot2_demand_largest_free_entry());
    g_hook_create_subheap = reinterpret_cast<HookCreateSubheap>(slot2_demand_create_subheap_entry());
    auto reset = [&](bool demand) {
        g_backing = {};
        g_backing.demand = demand;
        g_backing.base = 0x7f0000000000ull;
        g_backing.bytes = 16 * kChunk;
        g_sub_env.reset();
        host::app::Slot2DemandGameForTest game;
        fill_subheap_game(game);
        game.pipeline_cache_alloc = reinterpret_cast<uint64_t>(&model_pipeline_cache_alloc);
        game.alloc_resource_mem = reinterpret_cast<uint64_t>(&model_alloc_resource_mem);
        game.shadow_alias_alloc = reinterpret_cast<uint64_t>(&model_pipeline_cache_alloc);
        host::app::slot2_demand_bind_for_test(game);
        host::app::Slot2DemandBacking b;
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* base, uint64_t* bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            *base = bk.base;
            *bytes = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.live.erase(va) == 0;
            bk.releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);
        g_root.init(g_backing.base, g_backing.bytes);
    };
    const uint64_t base = 0x7f0000000000ull;
    auto has_live = [&](uint64_t va, uint64_t bytes) {
        const auto it = g_backing.live.find(va);
        return it != g_backing.live.end() && it->second == bytes;
    };
    auto check_guest_fields = [&](const GuestAllocator& a) -> bool {
        if (!a.spare_records_intact())
            return false;
        const uint64_t end_off = a.end_offset();
        const uint64_t used = a.mem_used();
        if (end_off > a.capacity() || end_off < used)
            return false;
        const uint64_t avail = end_off - used;
        const uint64_t lfb = hook_largest_free(const_cast<uint8_t*>(a.bytes));
        if (lfb > avail)
            return false;
        if (lfb > 0) {
            // Exact GetFragmentationPercent (0x14078afa0) check: avail > 0 (no div-by-zero) and result in [0, 100].
            if (avail == 0)
                return false;
            const uint64_t pct = (lfb * 100ull) / avail;
            if (pct > 100ull)
                return false;
        }
        return true;
    };

    // Low end: one chunk committed for the first allocation in it, none for the next; an allocation that would
    // cross a boundary starts the next chunk (chunk 0's free remainder [63.5 MiB, 64 MiB) stays usable).
    {
        reset(true);
        const uint64_t a = g_hook_low(g_root.bytes, 63 * kMiB, 0x100);
        const uint64_t b2 = g_hook_low(g_root.bytes, kMiB / 2, 0x100);
        const size_t commits_two = g_backing.commits.size();
        const uint64_t c = g_hook_low(g_root.bytes, 2 * kMiB, 0x10000);
        const uint64_t d = g_hook_low(g_root.bytes, 0, 0); // size 0 -> 1, align 0 -> 0x10, as 0x14221a620
        const bool ok = a == base && b2 == base + 63 * kMiB && commits_two == 1 && has_live(base, kChunk) &&
                        c == base + kChunk && has_live(base + kChunk, kChunk) && g_backing.commits.size() == 2 &&
                        d == base + 63 * kMiB + kMiB / 2 && check_guest_fields(g_root) && !g_backing.overlap;
        char det[200];
        std::snprintf(det, sizeof det, "a=+0x%llx b=+0x%llx c=+0x%llx d=+0x%llx commits=%zu",
                      static_cast<unsigned long long>(a - base), static_cast<unsigned long long>(b2 - base),
                      static_cast<unsigned long long>(c - base), static_cast<unsigned long long>(d - base),
                      g_backing.commits.size());
        report("slot2_demand_low_end_never_crosses_a_chunk_and_commits_once", ok, det);

        // Frees: the chunk leaves the card only with its last allocation; unknown pointers are ignored.
        hook_free(g_root.bytes, base + 0x123456);
        hook_free(g_root.bytes, a);
        hook_free(g_root.bytes, b2);
        const bool kept = g_backing.releases.empty();
        hook_free(g_root.bytes, d);
        const bool released0 =
            g_backing.releases.size() == 1 && g_backing.releases[0] == base && !has_live(base, kChunk);
        hook_free(g_root.bytes, c);
        const uint64_t again = g_hook_low(g_root.bytes, 4 * kMiB, 0x100);
        report("slot2_demand_chunk_released_with_its_last_allocation_and_recommitted",
               kept && released0 && g_backing.releases.size() == 2 && again == base && has_live(base, kChunk) &&
                   g_backing.commits.size() == 3 && host::app::slot2_demand_stats().live_allocations == 1 &&
                   check_guest_fields(g_root) && !g_backing.overlap,
               "releases=" + std::to_string(g_backing.releases.size()) +
                   " commits=" + std::to_string(g_backing.commits.size()));
    }

    // High end (permanent), double-ended with the low end: scans from highest chunk downward without ever crossing or
    // wasting boundary padding; chunk 15's unused [0, 63M) remains reusable; larger ones take whole chunks; frees
    // ignore permanent high-end pointers and GetSize returns 0 for them.
    {
        reset(true);
        const uint64_t lo = g_hook_low(g_root.bytes, kMiB, 0x100);
        const uint64_t h1 = hook_high(g_root.bytes, kMiB, 0x100);
        const uint64_t h2 = hook_high(g_root.bytes, 63 * kMiB + kMiB / 2, 0x100); // skips chunk 15 -> chunk 14, 0 pad!
        const uint64_t h3 = hook_high(g_root.bytes, 100 * kMiB, 0x100);
        hook_free(g_root.bytes, h1);
        const uint64_t h1_sz = hook_get_size(g_root.bytes, h1);
        // Chunk 15's [0, 63M) was NOT wasted as a pad — a subsequent 62M high-end alloc fits right inside chunk 15!
        const uint64_t h4 = hook_high(g_root.bytes, 62 * kMiB, 0x100);
        const auto st = host::app::slot2_demand_stats();
        const bool ok = lo == base && h1 == base + 1023 * kMiB && h2 == base + 896 * kMiB + kMiB / 2 &&
                        h3 == base + 768 * kMiB && h4 == base + 961 * kMiB && h1_sz == 0 && has_live(base, kChunk) &&
                        has_live(base + 15 * kChunk, kChunk) && has_live(base + 14 * kChunk, kChunk) &&
                        has_live(base + 12 * kChunk, 2 * kChunk) && g_backing.commits.size() == 4 &&
                        g_backing.releases.empty() && st.large_allocations == 1 && check_guest_fields(g_root) &&
                        !g_backing.overlap;
        // Chunks 1..11 (the middle gap) never reach the card.
        char det[220];
        std::snprintf(det, sizeof det, "h1=+%lluM h2=+0x%llx h3=+%lluM h4=+%lluM commits=%zu",
                      static_cast<unsigned long long>((h1 - base) >> 20), static_cast<unsigned long long>(h2 - base),
                      static_cast<unsigned long long>((h3 - base) >> 20),
                      static_cast<unsigned long long>((h4 - base) >> 20), g_backing.commits.size());
        report("slot2_demand_high_end_packs_chunks_without_pads_and_middle_gap_stays_off_card", ok, det);
    }

    // Larger than a chunk at the low end: rounded up to whole chunks and chunk-aligned, one span, released on free.
    {
        reset(true);
        const uint64_t a = g_hook_low(g_root.bytes, kMiB, 0x100);
        const uint64_t big = g_hook_low(g_root.bytes, 100 * kMiB, 0x100);
        const bool placed = a == base && big == base + kChunk && has_live(base + kChunk, 2 * kChunk) &&
                            g_backing.commits.size() == 2 && check_guest_fields(g_root);
        hook_free(g_root.bytes, big);
        report("slot2_demand_large_allocation_takes_whole_chunks_as_one_span",
               placed && g_backing.releases.size() == 1 && g_backing.releases[0] == base + kChunk &&
                   check_guest_fields(g_root) && !g_backing.overlap,
               "big=+" + std::to_string((big - base) >> 20) + "M");
    }

    // The sub-heap: grcGpuHeap_CreatePool2Subheap (0x145b1a6e0) carves whole chunks with none on the card, allocates
    // 0x51000 records from Pool 0 + 0xa0 sysMemPool2Allocator, populates all 4 globals, no-ops on same size, commits
    // chunks on sub-heap allocations, and releases everything cleanly on shutdown teardown.
    {
        reset(true);
        const uint64_t a = g_hook_low(g_root.bytes, kMiB, 0x100);
        g_hook_create_subheap(130 * kMiB);
        const uint64_t carve = g_sub_env.carve_va;
        GuestAllocator* sub = g_sub_env.current_sub();
        const size_t events_after_first = g_sub_env.events.size();
        // Same-size call must be an exact no-op (0x145b1a6e7 cmp [g_GfxPool2SubheapCurrentBytes], rcx; je ret).
        g_hook_create_subheap(130 * kMiB);
        const bool noop_ok = g_sub_env.events.size() == events_after_first && g_sub_env.carve_va == carve &&
                             g_sub_env.current_sub() == sub;
        const bool carve_ok = carve == base + kChunk && sub != nullptr && g_sub_env.current_bytes == 130 * kMiB &&
                              g_sub_env.records != nullptr && g_sub_env.last_pool0_size == 0x51000 &&
                              g_sub_env.last_pool0_align == 0x10 && g_sub_env.last_thunk_size == 0xa0 &&
                              g_sub_env.last_thunk_align == 8 && g_sub_env.last_ctor_records == 0x4000 &&
                              g_backing.commits.size() == 1 && host::app::slot2_demand_stats().carves == 1;
        const uint64_t s1 = g_hook_low(sub->bytes, 2 * kMiB, 0x100);
        const uint64_t s2 = g_hook_low(sub->bytes, 63 * kMiB, 0x100); // crosses the sub-heap's first boundary
        const uint64_t s3 = hook_high(sub->bytes, kMiB, 0x100);
        const bool sub_ok = s1 == carve && s2 == carve + kChunk && s3 == carve + 129 * kMiB &&
                            has_live(carve, kChunk) && has_live(carve + kChunk, kChunk) &&
                            has_live(carve + 2 * kChunk, kChunk) && g_backing.commits.size() == 4 &&
                            check_guest_fields(*sub);
        hook_free(sub->bytes, s1);
        const bool s1_released = g_backing.releases.size() == 1 && g_backing.releases[0] == carve;
        // Shutdown teardown (gfxPipelineRecords_ReleaseAll): root allocation stays; carve free releases s2's & s3's.
        g_sub_env.release_all();
        const bool carve_freed = g_backing.releases.size() == 3 && !has_live(carve + kChunk, kChunk) &&
                                 !has_live(carve + 2 * kChunk, kChunk) && has_live(base, kChunk) &&
                                 g_sub_env.live_records.empty() && g_sub_env.live_subheaps.empty() &&
                                 g_sub_env.misrouted_frees == 0 && g_sub_env.pool0_errors == 0;
        hook_free(g_root.bytes, a);
        char det[200];
        std::snprintf(
            det, sizeof det, "carve=+%lluM s1=+%lluM s2=+%lluM s3=+%lluM commits=%zu releases=%zu",
            static_cast<unsigned long long>((carve - base) >> 20), static_cast<unsigned long long>((s1 - base) >> 20),
            static_cast<unsigned long long>((s2 - base) >> 20), static_cast<unsigned long long>((s3 - base) >> 20),
            g_backing.commits.size(), g_backing.releases.size());
        report("slot2_demand_subheap_carve_unbacked_and_its_allocations_commit",
               carve_ok && noop_ok && sub_ok && s1_released && carve_freed && g_backing.live.empty() &&
                   host::app::slot2_demand_stats().live_allocations == 0 && check_guest_fields(g_root) &&
                   !g_backing.overlap,
               det);
    }

    // No demand-backed heap (e.g. W-pool ReBAR single allocation): flat unchunked Slot2Arena with zero
    // commits/releases.
    {
        reset(false);
        const uint64_t a = g_hook_low(g_root.bytes, 63 * kMiB, 0x100);
        const uint64_t c = g_hook_low(g_root.bytes, 2 * kMiB, 0x100); // crosses 64 MiB in flat mode
        const uint64_t big = g_hook_low(g_root.bytes, 100 * kMiB, 0x100);
        const uint64_t h = hook_high(g_root.bytes, 2 * kMiB, 0x100);
        const bool sizes_ok = hook_get_size(g_root.bytes, a) == 63 * kMiB &&
                              hook_get_size(g_root.bytes, c) == 2 * kMiB &&
                              hook_get_size(g_root.bytes, big) == 100 * kMiB && hook_get_size(g_root.bytes, h) == 0;
        const bool fields_before = check_guest_fields(g_root) && g_root.mem_used() == 165 * kMiB &&
                                   g_root.mem_available() == (1024 - 167) * kMiB;
        hook_free(g_root.bytes, a);
        const bool fields_after = check_guest_fields(g_root) && g_root.mem_used() == 102 * kMiB &&
                                  g_root.mem_available() == (1024 - 104) * kMiB;
        report("slot2_demand_without_a_demand_heap_uses_flat_arena",
               a == base && c == base + 63 * kMiB && big == base + 65 * kMiB && h == base + 1022 * kMiB && sizes_ok &&
                   fields_before && fields_after && g_backing.commits.empty() && g_backing.releases.empty(),
               "c=+" + std::to_string((c - base) >> 20) + "M big=+" + std::to_string((big - base) >> 20) + "M");
    }

    // Calling slot2_demand_stats() while g.mu is held on the same thread (as in slot2_stop -> stop report) must not
    // self-deadlock and must return immediately with lock_held == true.
    {
        reset(true);
        struct ProbeCtx {
            Backing* inner = nullptr;
            bool called = false;
            host::app::Slot2DemandStats inside{};
        } pctx{&g_backing};
        host::app::Slot2DemandBacking b{};
        b.ctx = &pctx;
        b.heap = [](void* ctx, uint64_t* b_out, uint64_t* s_out) {
            auto& bk = *static_cast<ProbeCtx*>(ctx)->inner;
            *b_out = bk.base;
            *s_out = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto* pc = static_cast<ProbeCtx*>(ctx);
            pc->inside = host::app::slot2_demand_stats(); // called with g.mu held on this same thread
            pc->called = true;
            pc->inner->commits.push_back({va, bytes});
            pc->inner->live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<ProbeCtx*>(ctx)->inner;
            bk.live.erase(va);
            bk.releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);
        const uint64_t a = g_hook_low(g_root.bytes, kMiB, 0x100);
        const auto outside = host::app::slot2_demand_stats();
        const bool ok =
            a == base && pctx.called && pctx.inside.lock_held && !outside.lock_held && outside.live_allocations == 1;
        report("slot2_demand_stats_under_lock_reports_lock_held", ok,
               "called=" + std::to_string(pctx.called) + " inside_held=" + std::to_string(pctx.inside.lock_held) +
                   " outside_held=" + std::to_string(outside.lock_held));
    }

    // RT mode switch recreation via C++ grcGpuHeap_CreatePool2Subheap replacement: verifies BOTH stock bugs are fixed:
    //   1. Old gfx_pool2_subheap is unregistered, destroyed & nulled (and its Slot2Arena torn down) BEFORE freeing
    //      old g_GfxPool2SubheapCarve via j_gfxBvh_FreeOutput (zero misrouted frees, old carve VA reused cleanly).
    //   2. Old 0x51000-byte g_GfxPool2SubheapRecords is freed back to Pool 0 before allocating the new one (0 leaks).
    {
        reset(true);
        g_hook_create_subheap(130 * kMiB);
        const uint64_t carve1 = g_sub_env.carve_va;
        void* const records1 = g_sub_env.records;
        GuestAllocator* const sub1 = g_sub_env.current_sub();
        const uint64_t s1 = g_hook_low(sub1->bytes, 2 * kMiB, 0x100);
        const uint64_t s2 = hook_high(sub1->bytes, kMiB, 0x100);
        const bool chunks_live_before = has_live(carve1, kChunk) && has_live(carve1 + 2 * kChunk, kChunk);

        g_sub_env.events.clear();
        g_hook_create_subheap(250 * kMiB);
        const uint64_t carve2 = g_sub_env.carve_va;
        void* const records2 = g_sub_env.records;
        GuestAllocator* const sub2 = g_sub_env.current_sub();

        const std::vector<std::string> want_order = {
            "unregister",  "dtor(global_null=1)", "pool0_free", "free_output_to_root",
            "pool0_alloc", "alloc_thunk",         "ctor",
        };
        const bool order_ok = g_sub_env.events == want_order;
        const bool old_released = !has_live(carve1, kChunk) && !has_live(carve1 + 2 * kChunk, kChunk) &&
                                  g_backing.live.empty() && g_sub_env.misrouted_frees == 0 &&
                                  g_sub_env.pool0_allocs == 2 && g_sub_env.pool0_frees == 1 &&
                                  g_sub_env.live_records.size() == 1 && g_sub_env.live_records.count(records2) == 1 &&
                                  g_sub_env.live_subheaps.size() == 1 && g_sub_env.pool0_errors == 0 &&
                                  records1 != nullptr && records2 != nullptr;

        // New sub-heap built over carve2 reuses base and allocates/releases cleanly.
        const uint64_t n1 = g_hook_low(sub2->bytes, 2 * kMiB, 0x100);
        const bool new_ok = n1 == carve2 && has_live(carve2, kChunk) && g_sub_env.current_bytes == 250 * kMiB;
        hook_free(sub2->bytes, n1);
        g_sub_env.release_all();
        const bool ok = carve1 == base && s1 == carve1 && s2 == carve1 + 129 * kMiB && chunks_live_before &&
                        carve2 == base && order_ok && old_released && new_ok && g_backing.live.empty() &&
                        g_sub_env.live_records.empty() && g_sub_env.live_subheaps.empty() &&
                        check_guest_fields(g_root) && !g_backing.overlap;
        std::string evs;
        for (const std::string& e : g_sub_env.events)
            evs += e + " ";
        report("slot2_demand_create_subheap_destroys_before_free_and_frees_records", ok,
               "order=" + std::to_string(order_ok) + " misrouted=" + std::to_string(g_sub_env.misrouted_frees) +
                   " p0_live=" + std::to_string(g_sub_env.live_records.size()) + " events=[" + evs + "]");
    }

    // Repeated RT mode switches (250 MiB <-> 700 MiB) in a 1024 MiB slot-2 heap must never exhaust guest VA space
    // and must never leak Pool 0 0x51000-byte record blocks or sysMemPool2Allocator objects.
    {
        reset(true);
        bool all_ok = true;
        uint64_t last_va = 0;
        for (int i = 0; i < 10; ++i) {
            const uint64_t want = (i % 2 == 0) ? (250 * kMiB) : (700 * kMiB);
            g_hook_create_subheap(want);
            const uint64_t c = g_sub_env.carve_va;
            GuestAllocator* sub = g_sub_env.current_sub();
            all_ok &= (c == base) && (sub != nullptr) && (g_sub_env.live_records.size() == 1) &&
                      (g_sub_env.live_subheaps.size() == 1) && (g_sub_env.misrouted_frees == 0) &&
                      (g_sub_env.pool0_errors == 0);
            last_va = c;
            if (!c || !sub)
                break;
            const uint64_t sub_a = g_hook_low(sub->bytes, 4 * kMiB, 0x100);
            const uint64_t sub_h = hook_high(sub->bytes, 1 * kMiB, 0x100);
            all_ok &= (sub_a == c) && (sub_h != 0) && check_guest_fields(*sub) && check_guest_fields(g_root);
        }
        g_sub_env.release_all();
        report("slot2_demand_repeated_carve_switches_never_leak_guest_va_or_records",
               all_ok && last_va == base && g_backing.live.empty() && g_sub_env.live_records.empty() &&
                   g_sub_env.live_subheaps.empty() && g_sub_env.pool0_allocs == 10 && g_sub_env.pool0_frees == 10 &&
                   g_sub_env.misrouted_frees == 0 && !g_backing.overlap,
               "p0_allocs=" + std::to_string(g_sub_env.pool0_allocs) + " p0_frees=" +
                   std::to_string(g_sub_env.pool0_frees) + " misrouted=" + std::to_string(g_sub_env.misrouted_frees));
    }

    // Properly releasing a subheap and reusing its VA for an unrelated root allocation before the next create_subheap
    // must leave the unrelated allocation untouched and place the new carve in the next free chunk span.
    {
        reset(true);
        g_hook_create_subheap(128 * kMiB);
        const uint64_t c1 = g_sub_env.carve_va;
        g_sub_env.release_all();
        const uint64_t other = g_hook_low(g_root.bytes, 4 * kMiB, 0x100); // reuses base
        g_hook_create_subheap(128 * kMiB);
        const uint64_t c2 = g_sub_env.carve_va;
        const bool ok = c1 == base && other == base && c2 == base + kChunk && has_live(base, kChunk) &&
                        check_guest_fields(g_root) && !g_backing.overlap;
        g_sub_env.release_all();
        hook_free(g_root.bytes, other);
        report("slot2_demand_carve_replace_preserves_reallocated_root_block",
               ok && g_backing.live.empty() && g_sub_env.live_records.empty(),
               "other=+" + std::to_string((other - base) >> 20) + "M c2=+" + std::to_string((c2 - base) >> 20) + "M");
    }

    // GetLargestAvailableBlock (vtable slot 16, 0x144ee2960) must respect 64 MiB chunk boundaries so
    // CRtBvhBuilder_CanAllocateBlas (0x144ee28e0) never accepts a BLAS that slot2_alloc_low rejects.
    {
        // Case 1: 128 MiB heap with [0, 36M) low and [96M, 128M) high -> chunk 0 has 28M, chunk 1 has 32M.
        // Largest free MUST report 32M (not 60M), match slot2_alloc_low (33M rejected, 32M accepted), then 28M.
        reset(true);
        g_backing.bytes = 2 * kChunk; // 128 MiB
        g_root.init(g_backing.base, g_backing.bytes);
        (void)g_hook_low(g_root.bytes, 36 * kMiB, 0x100); // [0, 36M)
        (void)hook_high(g_root.bytes, 32 * kMiB, 0x100);  // [96M, 128M)
        const uint64_t got_straddle = hook_largest_free(g_root.bytes);
        const uint64_t got_cached = hook_largest_free(g_root.bytes);
        const uint64_t try_33 = g_hook_low(g_root.bytes, 33 * kMiB, 0x100);
        const uint64_t try_32 = g_hook_low(g_root.bytes, 32 * kMiB, 0x100);
        const uint64_t after_32 = hook_largest_free(g_root.bytes); // [36M, 64M) = 28M remains
        const bool c1_fields = check_guest_fields(g_root);

        // Case 2: 256 MiB heap:
        //   - chunk 0 Free (64M), chunk 1 has 28M used (36M free), chunks 2..3 used -> largest_free = 64M.
        //   - chunk 0 has 10M used (54M free), chunks 1..2 Free (128M), chunk 3 has 56M used (8M free) -> 128M.
        reset(true);
        g_backing.bytes = 4 * kChunk;
        g_root.init(g_backing.base, g_backing.bytes);
        const uint64_t c0_tmp = g_hook_low(g_root.bytes, 64 * kMiB, 0x100);  // chunk 0
        const uint64_t c1_blk = g_hook_low(g_root.bytes, 28 * kMiB, 0x100);  // chunk 1 (36M free)
        const uint64_t c23_blk = hook_high(g_root.bytes, 128 * kMiB, 0x100); // chunks 2..3
        hook_free(g_root.bytes, c0_tmp);                                     // chunk 0 Free (64M)
        const uint64_t got_100m = hook_largest_free(g_root.bytes);
        const bool c2a_fields = check_guest_fields(g_root);
        (void)c1_blk;
        (void)c23_blk;

        reset(true);
        g_backing.bytes = 4 * kChunk;
        g_root.init(g_backing.base, g_backing.bytes);
        (void)g_hook_low(g_root.bytes, 10 * kMiB, 0x100); // chunk 0 (54M free)
        (void)hook_high(g_root.bytes, 56 * kMiB, 0x100);  // chunk 3 (8M free); chunks 1..2 Free (128M)
        const uint64_t got_190m = hook_largest_free(g_root.bytes);
        const bool c2b_fields = check_guest_fields(g_root);

        // Case 3: !demand_heap() uses flat arena (returns 60M on [36M, 96M)).
        reset(false);
        g_backing.bytes = 2 * kChunk;
        g_root.init(g_backing.base, g_backing.bytes);
        (void)g_hook_low(g_root.bytes, 36 * kMiB, 0x100);
        (void)hook_high(g_root.bytes, 32 * kMiB, 0x100);
        const uint64_t got_flat = hook_largest_free(g_root.bytes);
        const bool c3_fields = check_guest_fields(g_root);

        const bool ok = got_straddle == 32 * kMiB && got_cached == 32 * kMiB && try_33 == 0 &&
                        try_32 == base + 64 * kMiB && after_32 == 28 * kMiB && got_100m == 64 * kMiB &&
                        got_190m == 128 * kMiB && got_flat == 60 * kMiB && c1_fields && c2a_fields && c2b_fields &&
                        c3_fields;
        char det[220];
        std::snprintf(det, sizeof det, "straddle=%lluM after32=%lluM 100m=%lluM 190m=%lluM flat=%lluM",
                      static_cast<unsigned long long>(got_straddle >> 20),
                      static_cast<unsigned long long>(after_32 >> 20), static_cast<unsigned long long>(got_100m >> 20),
                      static_cast<unsigned long long>(got_190m >> 20), static_cast<unsigned long long>(got_flat >> 20));
        report("slot2_demand_largest_free_respects_64mib_chunk_boundaries", ok, det);
    }

    // Stock sub_1410ca6d0 normalizes align < 5 to 4 (0x1410ca6e0..0x1410ca6e9): align == 3 (and 1, 2) must succeed.
    {
        reset(true);
        const uint64_t a3 = g_hook_low(g_root.bytes, 100, 3);
        const uint64_t a1 = g_hook_low(g_root.bytes, 5, 1);
        const uint64_t a2 = g_hook_low(g_root.bytes, 7, 2);
        const bool ok = a3 == base && a1 == base + 100 && a2 == base + 108 && (a3 % 4 == 0) && (a1 % 4 == 0) &&
                        (a2 % 4 == 0) && has_live(base, kChunk) && check_guest_fields(g_root) && !g_backing.overlap;
        hook_free(g_root.bytes, a3);
        hook_free(g_root.bytes, a1);
        hook_free(g_root.bytes, a2);
        report("slot2_demand_low_end_normalizes_align_below_5", ok && g_backing.live.empty(),
               "a3=+0x" + std::to_string(a3 - base) + " a1=+0x" + std::to_string(a1 - base) + " a2=+0x" +
                   std::to_string(a2 - base));
    }

    // P5: With commit_cpu_only/release_cpu_only wired (production path), BVH sub-heap (!root) and pipeline-cache
    // shader blobs route strictly to CPU-only anonymous RAM (0 VRAM commits), while GPU root allocations still
    // commit VRAM.
    {
        reset(true);
        host::app::Slot2DemandBacking b;
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* out_base, uint64_t* out_bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            *out_base = bk.base;
            *out_bytes = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.live.erase(va) == 0;
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.cpu_only_live.erase(va) == 0;
            bk.cpu_only_releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);

        const uint64_t gpu_root = g_hook_low(g_root.bytes, kMiB, 0x100);
        const size_t vram_commits_after_root = g_backing.commits.size();

        // Pipeline cache shader blob (~200 MiB): whole chunks, CPU-only, 0 VRAM commits.
        const uint64_t pcache = host_slot2_on_pipeline_cache_alloc(200 * kMiB, 0x100);
        const size_t vram_commits_after_pcache = g_backing.commits.size();
        const size_t cpu_commits_after_pcache = g_backing.cpu_only_commits.size();

        // BVH sub-heap carve + allocations: CPU-only, 0 VRAM commits.
        g_hook_create_subheap(130 * kMiB);
        GuestAllocator* sub = g_sub_env.current_sub();
        const uint64_t bvh1 = g_hook_low(sub->bytes, 2 * kMiB, 0x100);
        const uint64_t bvh2 = hook_high(sub->bytes, kMiB, 0x100);
        const size_t vram_commits_after_bvh = g_backing.commits.size();
        const auto st_peak = host::app::slot2_demand_stats();
        const bool mid_fields = check_guest_fields(g_root) && check_guest_fields(*sub);

        hook_free(sub->bytes, bvh1);
        g_sub_env.release_all();
        hook_free(g_root.bytes, pcache);
        hook_free(g_root.bytes, gpu_root);
        const auto st_end = host::app::slot2_demand_stats();

        const bool ok =
            gpu_root == base && bvh1 != 0 && bvh2 != 0 && vram_commits_after_root == 1 && pcache == base + kChunk &&
            vram_commits_after_pcache == 1 && cpu_commits_after_pcache == 1 && vram_commits_after_bvh == 1 &&
            g_backing.cpu_only_commits.size() == 3 && g_backing.cpu_only_releases.size() == 3 &&
            g_backing.releases.size() == 1 && g_backing.live.empty() && g_backing.cpu_only_live.empty() &&
            !g_backing.overlap && st_peak.cpu_only_allocations == 3 && st_peak.cpu_only_peak_bytes == 6 * kChunk &&
            st_end.cpu_only_live_bytes == 0 && st_end.live_allocations == 0 && mid_fields && check_guest_fields(g_root);
        char det[220];
        std::snprintf(det, sizeof det, "vram_commits=%zu cpu_commits=%zu cpu_releases=%zu peak=%lluM allocs=%llu",
                      g_backing.commits.size(), g_backing.cpu_only_commits.size(), g_backing.cpu_only_releases.size(),
                      static_cast<unsigned long long>(st_peak.cpu_only_peak_bytes >> 20),
                      static_cast<unsigned long long>(st_peak.cpu_only_allocations));
        report("slot2_demand_cpu_only_routes_bvh_subheap_and_pipeline_cache_off_vram", ok, det);
    }

    // A10: gfx_pool2_subheap 0-VRAM anonymous-RAM backing is gated on native Vulkan RT (`bvh_subheap_cpu_only`).
    // When native RT is inactive (`bvh_subheap_cpu_only = false`), BVH sub-heap allocations route to VRAM (`commit`)
    // while pipeline cache shader blobs still stay CPU-only (0 VRAM).
    {
        reset(true);
        host::app::Slot2DemandBacking b;
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* out_base, uint64_t* out_bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            *out_base = bk.base;
            *out_bytes = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.live.erase(va) == 0;
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.cpu_only_live.erase(va) == 0;
            bk.cpu_only_releases.push_back(va);
        };
        b.bvh_subheap_cpu_only = false;
        host::app::slot2_demand_set_backing(b);

        // Pipeline cache stays CPU-only even when native RT is off.
        const uint64_t pcache = host_slot2_on_pipeline_cache_alloc(128 * kMiB, 0x100);
        const size_t vram_after_pcache = g_backing.commits.size();
        const size_t cpu_after_pcache = g_backing.cpu_only_commits.size();

        // BVH sub-heap carve (0 commits itself) + small/high sub-allocations route to VRAM when native RT is off.
        g_hook_create_subheap(130 * kMiB);
        const uint64_t carve = g_sub_env.carve_va;
        GuestAllocator* sub = g_sub_env.current_sub();
        const size_t vram_after_carve = g_backing.commits.size();
        const uint64_t bvh_low = g_hook_low(sub->bytes, 2 * kMiB, 0x100);
        const uint64_t bvh_high = hook_high(sub->bytes, kMiB, 0x100);
        const size_t vram_after_bvh = g_backing.commits.size();
        const size_t cpu_after_bvh = g_backing.cpu_only_commits.size();

        hook_free(sub->bytes, bvh_low);
        g_sub_env.release_all();
        hook_free(g_root.bytes, pcache);
        const auto st_end = host::app::slot2_demand_stats();

        const bool ok = pcache != 0 && carve != 0 && bvh_low != 0 && bvh_high != 0 && vram_after_pcache == 0 &&
                        cpu_after_pcache == 1 && vram_after_carve == 0 && vram_after_bvh == 2 && cpu_after_bvh == 1 &&
                        g_backing.releases.size() == 2 && g_backing.cpu_only_releases.size() == 1 &&
                        g_backing.live.empty() && g_backing.cpu_only_live.empty() && !g_backing.overlap &&
                        st_end.cpu_only_live_bytes == 0 && st_end.live_allocations == 0 && check_guest_fields(g_root);
        char det[200];
        std::snprintf(det, sizeof det, "vram_commits=%zu cpu_commits=%zu vram_rel=%zu cpu_rel=%zu",
                      g_backing.commits.size(), g_backing.cpu_only_commits.size(), g_backing.releases.size(),
                      g_backing.cpu_only_releases.size());
        report("slot2_demand_bvh_subheap_cpu_only_gated_on_native_rt", ok, det);
    }

    // Placed textures & shadow-cache slots route to dedicated CPU-only 64 MiB chunks (zero VRAM, never mixed with
    // GPU-visible buffer chunks), report exact GetSize, coalesce on free, and release empty 64 MiB chunks back.
    {
        reset(true);
        host::app::Slot2DemandBacking b;
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* base_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<Backing*>(ctx);
            *base_out = bk.base;
            *bytes_out = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.live.erase(va) == 0;
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.cpu_only_live.erase(va) == 0;
            bk.cpu_only_releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);

        // Interleave GPU-visible buffer + small CPU-only textures + shadow-cache slots + large >64 MiB texture + Pool0.
        const uint64_t gpu_buf = g_hook_low(g_root.bytes, 4 * kMiB, 0x100);
        const uint64_t tex_a = host_slot2_on_texture_alloc(0, 0, 16 * kMiB, 0x10000);
        const uint64_t sh_a = host_slot2_on_shadow_alias_alloc(8 * kMiB, 0x10000);
        const uint64_t tex_b = host_slot2_on_texture_alloc(0, 1, 32 * kMiB, 0x10000);
        const uint64_t tex_big = host_slot2_on_texture_alloc(0, 0, 128 * kMiB, 0x10000);
        const uint64_t pool0_tex = host_slot2_on_texture_alloc(0, 2, 4 * kMiB, 0x10000); // Pool 0: untouched!
        const uint64_t gpu_buf2 = g_hook_low(g_root.bytes, 2 * kMiB, 0x100);

        const bool segregated = (gpu_buf / kChunk) != (tex_a / kChunk) && (tex_a / kChunk) == (sh_a / kChunk) &&
                                (tex_a / kChunk) == (tex_b / kChunk) && (gpu_buf / kChunk) == (gpu_buf2 / kChunk);
        const bool sizes_ok =
            hook_get_size(g_root.bytes, tex_a) == 16 * kMiB && hook_get_size(g_root.bytes, sh_a) == 8 * kMiB &&
            hook_get_size(g_root.bytes, tex_b) == 32 * kMiB && hook_get_size(g_root.bytes, gpu_buf) == 4 * kMiB;
        const size_t vram_commits_mid = g_backing.commits.size();
        const size_t cpu_commits_mid = g_backing.cpu_only_commits.size();

        // Free tex_a + sh_a (24 MiB coalesced) and reuse with a 24 MiB texture without claiming another 64 MiB chunk.
        hook_free(g_root.bytes, tex_a);
        hook_free(g_root.bytes, sh_a);
        const uint64_t tex_reuse = host_slot2_on_texture_alloc(0, 0, 24 * kMiB, 0x10000);
        const bool reused_same_chunk =
            (tex_reuse / kChunk) == (tex_b / kChunk) && g_backing.cpu_only_commits.size() == cpu_commits_mid;

        // Free everything and verify full chunk reclamation on both VRAM and CPU-only sides.
        hook_free(g_root.bytes, tex_reuse);
        hook_free(g_root.bytes, tex_b);
        hook_free(g_root.bytes, tex_big);
        hook_free(g_root.bytes, gpu_buf);
        hook_free(g_root.bytes, gpu_buf2);
        const auto st_end = host::app::slot2_demand_stats();

        const bool ok = gpu_buf && tex_a && sh_a && tex_b && tex_big && pool0_tex == 0x550000000000ull && gpu_buf2 &&
                        segregated && sizes_ok && reused_same_chunk && vram_commits_mid == 1 && cpu_commits_mid == 2 &&
                        g_backing.live.empty() && g_backing.cpu_only_live.empty() && g_backing.releases.size() == 1 &&
                        g_backing.cpu_only_releases.size() == 2 && !g_backing.overlap &&
                        st_end.cpu_only_live_bytes == 0 && st_end.live_allocations == 0 && check_guest_fields(g_root);
        char det[220];
        std::snprintf(det, sizeof det, "seg=%d sz=%d reuse=%d vram=%zu/%zu cpu=%zu/%zu live=%llu", int(segregated),
                      int(sizes_ok), int(reused_same_chunk), g_backing.commits.size(), g_backing.releases.size(),
                      g_backing.cpu_only_commits.size(), g_backing.cpu_only_releases.size(),
                      static_cast<unsigned long long>(st_end.live_allocations));
        report("slot2_demand_texture_and_shadow_cpu_only_suballoc_segregates_and_reclaims", ok, det);
    }

    // Checking-only `on_free` callback: fires for BOTH sub-allocations inside a still-live 64 MiB chunk
    // (before any chunk release) AND last/large frees, with exact (va, bytes) and caller PC, while skipping
    // CPU-only (BVH sub-heap & pipeline cache), permanent high-end, and carve frees.
    {
        reset(true);
        struct FreeEvent {
            uint64_t va = 0;
            uint64_t bytes = 0;
            uint64_t caller_pc = 0;
        };
        struct FreeCtx {
            Backing* bk = nullptr;
            std::vector<FreeEvent> frees;
        } fctx{&g_backing, {}};

        host::app::Slot2DemandBacking b;
        b.ctx = &fctx;
        b.heap = [](void* ctx, uint64_t* b_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<FreeCtx*>(ctx)->bk;
            *b_out = bk.base;
            *bytes_out = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<FreeCtx*>(ctx)->bk;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<FreeCtx*>(ctx)->bk;
            bk.live.erase(va);
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<FreeCtx*>(ctx)->bk;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<FreeCtx*>(ctx)->bk;
            bk.cpu_only_live.erase(va);
            bk.cpu_only_releases.push_back(va);
        };
        b.on_free = [](void* ctx, uint64_t va, uint64_t bytes, uint64_t caller_pc) {
            static_cast<FreeCtx*>(ctx)->frees.push_back({va, bytes, caller_pc});
        };
        host::app::slot2_demand_set_backing(b);

        const uint64_t sub_a = g_hook_low(g_root.bytes, 0x4000, 0x100);
        const uint64_t sub_b = g_hook_low(g_root.bytes, 0x8000, 0x100);
        const uint64_t perm_hi = hook_high(g_root.bytes, kMiB, 0x100);
        const uint64_t pcache = host_slot2_on_pipeline_cache_alloc(128 * kMiB, 0x100);
        g_hook_create_subheap(64 * kMiB);
        GuestAllocator* sub = g_sub_env.current_sub();
        const uint64_t bvh1 = g_hook_low(sub->bytes, kMiB, 0x100);

        // Free sibling sub_a while sub_b keeps chunk 0 committed -> on_free MUST fire with exact span!
        hook_free(g_root.bytes, sub_a);
        const bool sub_a_fired = fctx.frees.size() == 1 && fctx.frees[0].va == sub_a && fctx.frees[0].bytes == 0x4000 &&
                                 fctx.frees[0].caller_pc != 0 && g_backing.releases.empty();

        // Free CPU-only / permanent / carve -> on_free MUST NOT fire.
        hook_free(g_root.bytes, perm_hi);
        hook_free(sub->bytes, bvh1);
        g_sub_env.release_all();
        hook_free(g_root.bytes, pcache);
        const bool skipped_non_gpu = (fctx.frees.size() == 1);

        // Free sub_b (last alloc in chunk 0) -> on_free fires AND chunk 0 releases.
        hook_free(g_root.bytes, sub_b);
        const bool sub_b_fired = fctx.frees.size() == 2 && fctx.frees[1].va == sub_b && fctx.frees[1].bytes == 0x8000 &&
                                 fctx.frees[1].caller_pc != 0 && g_backing.releases.size() == 1 &&
                                 g_backing.releases[0] == base;
        report("slot2_demand_on_free_hooks_suballocs_and_skips_cpu_only",
               sub_a_fired && skipped_non_gpu && sub_b_fired);
    }

    // Freeing a CpuOnlySub allocation while a sibling keeps the 64 MiB chunk live invokes
    // invalidate_cpu_only_sub(va, bytes) BEFORE the extent can be reused, while freeing the last sibling
    // releases the whole chunk directly.
    {
        reset(true);
        struct SubInvalCtx {
            Backing* bk = nullptr;
            std::vector<std::pair<uint64_t, uint64_t>> sub_invals;
        } sctx{&g_backing, {}};
        host::app::Slot2DemandBacking b{};
        b.ctx = &sctx;
        b.heap = [](void* ctx, uint64_t* base_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<SubInvalCtx*>(ctx)->bk;
            *base_out = bk.base;
            *bytes_out = bk.bytes;
            return true;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<SubInvalCtx*>(ctx)->bk;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<SubInvalCtx*>(ctx)->bk;
            bk.live.erase(va);
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<SubInvalCtx*>(ctx)->bk;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<SubInvalCtx*>(ctx)->bk;
            bk.cpu_only_live.erase(va);
            bk.cpu_only_releases.push_back(va);
        };
        b.invalidate_cpu_only_sub = [](void* ctx, uint64_t va, uint64_t bytes) {
            static_cast<SubInvalCtx*>(ctx)->sub_invals.push_back({va, bytes});
        };
        host::app::slot2_demand_set_backing(b);

        const uint64_t t1 = host_slot2_on_texture_alloc(0, 0, 0x20000, 0x10000);
        const uint64_t t2 = host_slot2_on_texture_alloc(0, 0, 0x30000, 0x10000);
        hook_free(g_root.bytes, t1);
        const bool first_inval = sctx.sub_invals.size() == 1 && sctx.sub_invals[0].first == t1 &&
                                 sctx.sub_invals[0].second == 0x20000 && g_backing.cpu_only_releases.empty();
        // Immediate re-allocation reuses t1's extent after invalidation ran.
        const uint64_t t3 = host_slot2_on_texture_alloc(0, 0, 0x20000, 0x10000);
        hook_free(g_root.bytes, t3);
        hook_free(g_root.bytes, t2);
        const bool last_releases_chunk = sctx.sub_invals.size() == 2 && t3 == t1 &&
                                         g_backing.cpu_only_releases.size() == 1 && g_backing.cpu_only_live.empty();
        report("slot2_demand_cpu_only_sub_free_invalidates_before_reuse", first_inval && last_releases_chunk);
    }

    // Rejected backing commits (GPU small/large, CPU-only chunk/large, and publish_cpu_only_sub) return 0 and cleanly
    // leave host and guest-mirrored state untouched.
    {
        reset(true);
        struct RejectCtx {
            Backing* bk = nullptr;
            bool allow_commit = false;
            bool allow_cpu_commit = false;
            bool allow_pub_sub = false;
            size_t pub_calls = 0;
        } rctx{&g_backing, false, false, false, 0};
        host::app::Slot2DemandBacking b{};
        b.ctx = &rctx;
        b.heap = [](void* ctx, uint64_t* base_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<RejectCtx*>(ctx)->bk;
            *base_out = bk.base;
            *bytes_out = bk.bytes;
            return true;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto* rc = static_cast<RejectCtx*>(ctx);
            if (!rc->allow_commit)
                return false;
            rc->bk->commits.push_back({va, bytes});
            rc->bk->live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto* rc = static_cast<RejectCtx*>(ctx);
            rc->bk->live.erase(va);
            rc->bk->releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto* rc = static_cast<RejectCtx*>(ctx);
            if (!rc->allow_cpu_commit)
                return false;
            rc->bk->cpu_only_commits.push_back({va, bytes});
            rc->bk->cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto* rc = static_cast<RejectCtx*>(ctx);
            rc->bk->cpu_only_live.erase(va);
            rc->bk->cpu_only_releases.push_back(va);
        };
        b.publish_cpu_only_sub = [](void* ctx, uint64_t, uint64_t) {
            auto* rc = static_cast<RejectCtx*>(ctx);
            ++rc->pub_calls;
            return rc->allow_pub_sub;
        };
        host::app::slot2_demand_set_backing(b);

        // Reject GPU small, GPU large, CPU-only sub chunk commit, and CPU-only large.
        const uint64_t rej_gpu_small = g_hook_low(g_root.bytes, 4 * kMiB, 0x100);
        const uint64_t rej_gpu_large = g_hook_low(g_root.bytes, 128 * kMiB, 0x100);
        const uint64_t rej_cpu_sub = host_slot2_on_texture_alloc(0, 0, 1 * kMiB, 0x10000);
        const uint64_t rej_cpu_large = host_slot2_on_pipeline_cache_alloc(128 * kMiB, 0x100);
        const auto st_after_rej = host::app::slot2_demand_stats();

        // Allow commit_cpu_only but reject publish_cpu_only_sub -> newly committed chunk MUST be released & rolled
        // back!
        rctx.allow_cpu_commit = true;
        const uint64_t rej_pub_new = host_slot2_on_texture_alloc(0, 0, 1 * kMiB, 0x10000);
        const auto st_after_pub_rej = host::app::slot2_demand_stats();
        const bool pub_new_rolled_back = (rej_pub_new == 0) && (g_backing.cpu_only_commits.size() == 1) &&
                                         (g_backing.cpu_only_releases.size() == 1) && g_backing.cpu_only_live.empty() &&
                                         (st_after_pub_rej.live_allocations == 0) &&
                                         (st_after_pub_rej.cpu_only_live_bytes == 0);

        // Now allow all commits & publishes -> arena MUST start cleanly at base (proving rollback freed it!).
        rctx.allow_commit = true;
        rctx.allow_pub_sub = true;
        const uint64_t ok_gpu = g_hook_low(g_root.bytes, 4 * kMiB, 0x100);
        const uint64_t ok_tex1 = host_slot2_on_texture_alloc(0, 0, 1 * kMiB, 0x10000);
        // Reject publish_cpu_only_sub on an EXISTING chunk -> chunk stays live, failed sub-alloc returns 0 cleanly.
        rctx.allow_pub_sub = false;
        const uint64_t rej_pub_existing = host_slot2_on_texture_alloc(0, 0, 1 * kMiB, 0x10000);
        rctx.allow_pub_sub = true;
        const uint64_t ok_tex2 = host_slot2_on_texture_alloc(0, 0, 1 * kMiB, 0x10000);
        hook_free(g_root.bytes, ok_tex2);
        hook_free(g_root.bytes, ok_tex1);
        hook_free(g_root.bytes, ok_gpu);
        const auto st_final = host::app::slot2_demand_stats();

        const bool ok_rej = (rej_gpu_small == 0) && (rej_gpu_large == 0) && (rej_cpu_sub == 0) &&
                            (rej_cpu_large == 0) && (st_after_rej.live_allocations == 0) &&
                            (st_after_rej.cpu_only_live_bytes == 0) && (st_after_rej.cpu_only_allocations == 0) &&
                            pub_new_rolled_back && (ok_gpu == base) && (ok_tex1 == base + kChunk) &&
                            (rej_pub_existing == 0) && (ok_tex2 == ok_tex1 + 1 * kMiB) &&
                            (st_final.live_allocations == 0) && (st_final.cpu_only_live_bytes == 0) &&
                            g_backing.live.empty() && g_backing.cpu_only_live.empty() && check_guest_fields(g_root);
        report("slot2_demand_rejected_commit_rolls_back_guest_and_host_state", ok_rej);
    }

    // Randomized fuzz across both chunked (demand) and flat (non-demand) modes: interleaves low/high/large/cpu-only/
    // carve/subheap/free/invalid-free operations and checks non-overlap, chunk segregation, GetSize, spare-record
    // preservation, and the exact [self+0x58] / [self+0x60] GetMemoryAvailable >= largest_free invariant on EVERY step.
    for (const bool demand_mode : {true, false}) {
        reset(demand_mode);
        host::app::Slot2DemandBacking b{};
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* base_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<Backing*>(ctx);
            *base_out = bk.base;
            *bytes_out = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.live.erase(va) == 0;
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<Backing*>(ctx);
            for (auto [lva, lb] : bk.live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            for (auto [lva, lb] : bk.cpu_only_live)
                bk.overlap |= va < lva + lb && lva < va + bytes;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.overlap |= bk.cpu_only_live.erase(va) == 0;
            bk.cpu_only_releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);

        uint64_t rng = demand_mode ? 0x243f6a8885a308d3ull : 0x13198a2e03707344ull;
        auto next_u64 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        struct Tracked {
            uint64_t va = 0;
            uint64_t len = 0;
            bool permanent = false;
            bool cpu_only = false;
            bool is_carve = false;
        };
        std::map<uint64_t, Tracked> root_live; // va -> Tracked
        std::map<uint64_t, Tracked> sub_live;
        bool sub_active = false;
        uint64_t sub_carve_va = 0;
        uint64_t sub_carve_cap = 0;
        bool fuzz_ok = true;
        std::string fail_why;

        auto insert_and_check = [&](std::map<uint64_t, Tracked>& tbl, const GuestAllocator& ga, uint64_t va,
                                    uint64_t req_len, uint64_t align, bool perm, bool cpu_only, bool is_carve,
                                    int step) {
            if (!va)
                return;
            if (va < ga.base() || va >= ga.base() + ga.capacity()) {
                fuzz_ok = false;
                fail_why = "oob va at step " + std::to_string(step);
                return;
            }
            if (align && ((va - ga.base()) % align) != 0) {
                fuzz_ok = false;
                fail_why = "misaligned va at step " + std::to_string(step);
                return;
            }
            const uint64_t reported = hook_get_size(const_cast<uint8_t*>(ga.bytes), va);
            if (perm) {
                if (reported != 0) {
                    fuzz_ok = false;
                    fail_why = "perm GetSize != 0 at step " + std::to_string(step);
                    return;
                }
            } else {
                if (reported < req_len || va + reported > ga.base() + ga.capacity()) {
                    fuzz_ok = false;
                    fail_why = "bad GetSize at step " + std::to_string(step);
                    return;
                }
            }
            const uint64_t actual_len = perm ? req_len : reported;
            // Verify small alloc stays in one chunk (chunked mode).
            if (demand_mode && !is_carve && actual_len <= kChunk && align <= kChunk) {
                if (((va - ga.base()) / kChunk) != ((va + actual_len - 1 - ga.base()) / kChunk)) {
                    fuzz_ok = false;
                    fail_why = "small alloc crossed chunk at step " + std::to_string(step);
                    return;
                }
            }
            // Verify zero overlap with existing live allocations in this arena.
            auto it = tbl.upper_bound(va);
            if (it != tbl.end() && va + actual_len > it->first) {
                fuzz_ok = false;
                fail_why = "overlap with next at step " + std::to_string(step);
                return;
            }
            if (it != tbl.begin()) {
                auto prev = std::prev(it);
                if (prev->first + prev->second.len > va) {
                    fuzz_ok = false;
                    fail_why = "overlap with prev at step " + std::to_string(step);
                    return;
                }
            }
            tbl[va] = Tracked{va, actual_len, perm, cpu_only, is_carve};
        };

        auto check_all_invariants = [&](int step) {
            if (!check_guest_fields(g_root)) {
                fuzz_ok = false;
                fail_why = "root guest fields invariant failed at step " + std::to_string(step);
                return;
            }
            uint64_t sum_low = 0;
            for (const auto& [k, t] : root_live)
                if (!t.permanent)
                    sum_low += t.len;
            if (g_root.mem_used() != sum_low) {
                fuzz_ok = false;
                fail_why = "root mem_used mismatch at step " + std::to_string(step);
                return;
            }
            if (sub_active && (!g_sub_env.current_sub() || !check_guest_fields(*g_sub_env.current_sub()))) {
                fuzz_ok = false;
                fail_why = "sub guest fields invariant failed at step " + std::to_string(step);
                return;
            }
            if (g_sub_env.misrouted_frees != 0 || g_sub_env.pool0_errors != 0 ||
                g_sub_env.live_records.size() != (sub_active ? 1u : 0u) ||
                g_sub_env.live_subheaps.size() != (sub_active ? 1u : 0u)) {
                fuzz_ok = false;
                fail_why = "subheap lifecycle leak/misroute at step " + std::to_string(step);
                return;
            }
            if (g_backing.overlap) {
                fuzz_ok = false;
                fail_why = "backing overlap at step " + std::to_string(step);
                return;
            }
            if (!demand_mode && (!g_backing.commits.empty() || !g_backing.cpu_only_commits.empty())) {
                fuzz_ok = false;
                fail_why = "flat mode committed backing at step " + std::to_string(step);
                return;
            }
        };

        constexpr uint64_t kAligns[] = {0, 1, 3, 4, 16, 256, 4096, 65536, 1ull << 20};
        for (int step = 0; step < 2500 && fuzz_ok; ++step) {
            const uint64_t r = next_u64() % 100;
            if (r < 28) {
                // Root GPU low alloc (mostly small, occasionally large)
                const uint64_t align_raw = kAligns[next_u64() % std::size(kAligns)];
                const uint64_t eff_align = align_raw == 0 ? 16 : (align_raw < 5 ? 4 : align_raw);
                const uint64_t sz =
                    (next_u64() % 10 == 0) ? ((65 + (next_u64() % 100)) * kMiB) : ((next_u64() % (8 * kMiB)) + 1);
                const uint64_t va = g_hook_low(g_root.bytes, sz, align_raw);
                insert_and_check(root_live, g_root, va, sz, eff_align, false, false, false, step);
            } else if (r < 45) {
                // Root CPU-only texture or shadow alias
                const uint64_t sz = ((next_u64() % 256) + 1) * 65536ull;
                const uint64_t va = (next_u64() & 1) ? host_slot2_on_texture_alloc(0, 0, sz, 0x10000)
                                                     : host_slot2_on_shadow_alias_alloc(sz, 0x10000);
                insert_and_check(root_live, g_root, va, sz, 0x10000, false, true, false, step);
            } else if (r < 48) {
                // Root high-end permanent alloc (rare so we don't permanently fill the entire heap immediately)
                const uint64_t align = 0x100;
                const uint64_t sz = ((next_u64() % 16) + 1) * 65536ull;
                const uint64_t va = hook_high(g_root.bytes, sz, align);
                insert_and_check(root_live, g_root, va, sz, align, true, false, false, step);
            } else if (r < 75 && !root_live.empty()) {
                // Free a random root entry (including occasionally permanent/unknown pointers to test no-op!)
                auto it = root_live.begin();
                std::advance(it, next_u64() % root_live.size());
                const Tracked t = it->second;
                if (t.is_carve) {
                    g_sub_env.release_all();
                    sub_active = false;
                    sub_live.clear();
                    sub_carve_va = 0;
                    root_live.erase(it);
                } else {
                    hook_free(g_root.bytes, t.va);
                    if (!t.permanent)
                        root_live.erase(it);
                }
            } else if (r < 80) {
                // Carve / re-carve BVH sub-heap via C++ grcGpuHeap_CreatePool2Subheap when space allows.
                const uint64_t want = (next_u64() & 1) ? (130 * kMiB) : (192 * kMiB);
                const uint64_t need_bytes = demand_mode ? ((want + kChunk - 1) / kChunk) * kChunk : want;
                if (sub_active && want == g_sub_env.current_bytes) {
                    g_hook_create_subheap(want); // same-size no-op
                } else if (hook_largest_free(g_root.bytes) >= need_bytes ||
                           (sub_active && need_bytes <= root_live.at(sub_carve_va).len)) {
                    if (sub_active) {
                        root_live.erase(sub_carve_va);
                        sub_active = false;
                        sub_live.clear();
                        sub_carve_va = 0;
                    }
                    g_hook_create_subheap(want);
                    const uint64_t cva = g_sub_env.carve_va;
                    if (cva) {
                        insert_and_check(root_live, g_root, cva, want, 0x100, false, false, true, step);
                        sub_active = true;
                        sub_carve_va = cva;
                        sub_carve_cap = want;
                    }
                }
            } else if (r < 92 && sub_active) {
                // Sub-heap alloc (low or high)
                GuestAllocator& cur_sub = *g_sub_env.current_sub();
                if ((next_u64() % 8) == 0) {
                    const uint64_t sz = ((next_u64() % 8) + 1) * 65536ull;
                    const uint64_t va = hook_high(cur_sub.bytes, sz, 0x100);
                    insert_and_check(sub_live, cur_sub, va, sz, 0x100, true, demand_mode, false, step);
                } else {
                    const uint64_t sz = ((next_u64() % 128) + 1) * 65536ull;
                    const uint64_t va = g_hook_low(cur_sub.bytes, sz, 0x100);
                    insert_and_check(sub_live, cur_sub, va, sz, 0x100, false, demand_mode, false, step);
                }
            } else if (sub_active && !sub_live.empty()) {
                // Free random sub-heap entry
                auto it = sub_live.begin();
                std::advance(it, next_u64() % sub_live.size());
                const Tracked t = it->second;
                hook_free(g_sub_env.current_sub()->bytes, t.va);
                if (!t.permanent)
                    sub_live.erase(it);
            } else {
                // Null / unknown free & GetSize checks
                hook_free(g_root.bytes, 0);
                hook_free(g_root.bytes, base + 0x1234567ull);
                if (hook_get_size(g_root.bytes, 0) != 0 || hook_get_size(g_root.bytes, base + 0x1234567ull) != 0) {
                    fuzz_ok = false;
                    fail_why = "unknown GetSize != 0";
                }
            }
            check_all_invariants(step);
        }

        // Drain all non-permanent root allocations (including any live carve) and verify clean state.
        for (auto it = root_live.begin(); it != root_live.end();) {
            if (!it->second.permanent) {
                if (it->second.is_carve) {
                    g_sub_env.release_all();
                    sub_active = false;
                    sub_live.clear();
                } else {
                    hook_free(g_root.bytes, it->first);
                }
                it = root_live.erase(it);
            } else {
                ++it;
            }
        }
        check_all_invariants(2500);
        const bool drained_ok = g_root.mem_used() == 0 && (root_live.empty() ? g_backing.live.empty() : true) &&
                                g_backing.cpu_only_live.empty();
        report(demand_mode ? "slot2_demand_fuzz_chunked_invariants_and_frag_div_safety"
                           : "slot2_demand_fuzz_flat_invariants_and_frag_div_safety",
               fuzz_ok && drained_ok,
               fuzz_ok && drained_ok ? ("2500 steps ok; perm_remaining=" + std::to_string(root_live.size()))
                                     : (fail_why.empty() ? "drain check failed" : fail_why));
        (void)sub_carve_cap;
    }

    // 64 KiB-aligned (non-64 MiB-aligned) demand heap base: large low/high spans and carves must align relative to
    // heap base (matching GpuMemory::commit chunk offsets) instead of failing absolute 64 MiB checks.
    {
        const uint64_t base_64k = 0x7f0000010000ull; // 64 KiB aligned, NOT 64 MiB aligned
        const uint64_t cap_64k = 8 * kChunk;
        g_backing = {};
        g_backing.demand = true;
        g_backing.base = base_64k;
        g_backing.bytes = cap_64k;
        g_root.init(base_64k, cap_64k);
        g_sub_env.reset();
        host::app::Slot2DemandBacking b{};
        b.ctx = &g_backing;
        b.heap = [](void* ctx, uint64_t* base_out, uint64_t* bytes_out) {
            auto& bk = *static_cast<Backing*>(ctx);
            *base_out = bk.base;
            *bytes_out = bk.bytes;
            return bk.demand;
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            auto& bk = *static_cast<Backing*>(ctx);
            if ((va - bk.base) % kChunk != 0)
                return false;
            bk.commits.push_back({va, bytes});
            bk.live[va] = bytes;
            return true;
        };
        b.release = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.live.erase(va);
            bk.releases.push_back(va);
        };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool) {
            auto& bk = *static_cast<Backing*>(ctx);
            if ((va - bk.base) % kChunk != 0)
                return false;
            bk.cpu_only_commits.push_back({va, bytes});
            bk.cpu_only_live[va] = bytes;
            return true;
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            auto& bk = *static_cast<Backing*>(ctx);
            bk.cpu_only_live.erase(va);
            bk.cpu_only_releases.push_back(va);
        };
        host::app::slot2_demand_set_backing(b);
        host::app::Slot2DemandGameForTest tg{};
        fill_subheap_game(tg);
        host::app::slot2_demand_bind_for_test(tg);

        const uint64_t lf0 = hook_largest_free(g_root.bytes);
        const uint64_t large_low = g_hook_low(g_root.bytes, 2 * kChunk, 0x10000);
        const uint64_t large_hi = hook_high(g_root.bytes, 2 * kChunk, 0x10000);
        g_hook_create_subheap(2 * kChunk);
        const uint64_t carve1 = g_sub_env.carve_va;
        GuestAllocator* sub = g_sub_env.current_sub();
        const uint64_t sub_a = g_hook_low(sub->bytes, 1 * kMiB, 0x100);
        hook_free(sub->bytes, sub_a);
        // Re-initialize empty subheap at a different base inside the carve (valid when live is empty).
        sub->init(carve1 + kChunk, kChunk);
        const uint64_t sub_b = g_hook_low(sub->bytes, 1 * kMiB, 0x100);
        hook_free(sub->bytes, sub_b);
        g_sub_env.release_all();
        hook_free(g_root.bytes, large_low);

        const bool ok_64k = (lf0 == cap_64k) && (large_low == base_64k) && (large_hi == base_64k + 6 * kChunk) &&
                            (carve1 == base_64k + 2 * kChunk) && (sub_a == carve1) && (sub_b == carve1 + kChunk) &&
                            (g_backing.live.size() == 1) && g_backing.live.count(large_hi) &&
                            g_backing.cpu_only_live.empty() && check_guest_fields(g_root);
        report("slot2_demand_non_64mib_aligned_base_and_empty_subheap_reinit", ok_64k);
    }
}

} // namespace

namespace game_events_test {
void run_slot2_demand_checks(const fs::path& patch_dir, const fs::path& game_exe) {
    slot2_demand_checks(patch_dir, game_exe);
}
} // namespace game_events_test
