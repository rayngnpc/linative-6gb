// Standalone CPU test. Link only arena_heap.cpp and rebar_prefault.cpp, not vkx or Vulkan: the driver and card
// below are doubles.
#include "diag/diag.h"
#include "gfx/memory/arena_heap.h"
#include "gfx/memory/rebar_prefault.h"

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>

namespace {
using namespace host::gfx::memory;
constexpr uint64_t MiB = 1ull << 20, base = 1ull << 32;
CardMemory::PressureState pressure;
uint64_t allocation_limit = UINT64_MAX;
uint64_t optional_bytes = 0;
bool real_mappings = false; // vkMapMemory maps the allocation's size read-only (the prefault checks)

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "arena_slab_test: %s\n", what);
        std::exit(1);
    }
}
} // namespace

// No memory is ever touched. Encode the request size in the buffer, including a driver padding
// requirement in the speculative allocation test. Return no device address (no address directory).
VkResult vkCreateBuffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* out) {
    *out = reinterpret_cast<VkBuffer>(info->size);
    return VK_SUCCESS;
}
void vkGetBufferMemoryRequirements(VkDevice, VkBuffer buf, VkMemoryRequirements* req) {
    *req = {reinterpret_cast<uintptr_t>(buf) + 256, 256, 3};
}
VkResult vkBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) { return VK_SUCCESS; }
VkResult vkMapMemory(VkDevice, VkDeviceMemory mem, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** out) {
    *out = &optional_bytes;
    if (real_mappings) {
        // Read-only: a write through the mapping kills the test. Left mapped (address space only).
        void* p = mmap(nullptr, reinterpret_cast<uintptr_t>(mem), PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                       -1, 0);
        check(p != MAP_FAILED, "map a stand-in block");
        (void)madvise(p, reinterpret_cast<uintptr_t>(mem), MADV_NOHUGEPAGE); // a page per fault, like TTM's first
        *out = p;
    }
    return VK_SUCCESS;
}
void vkDestroyBuffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {}
void vkUnmapMemory(VkDevice, VkDeviceMemory) {}
VkDeviceAddress vkGetBufferDeviceAddress(VkDevice, const VkBufferDeviceAddressInfo*) { return 0; }
VkResult vkFlushMappedMemoryRanges(VkDevice, uint32_t, const VkMappedMemoryRange*) { std::abort(); }

namespace host::gfx::memory {
CardMemory::~CardMemory() = default;
void CardMemory::set_heap_probe_for_test(std::function<std::pair<uint64_t, uint64_t>()> probe, bool) {
    pressure = {};
    pressure_level_.store(0);
    if (probe) {
        const auto [used, budget] = probe();
        pressure.valid = true;
        pressure.budget = budget;
        pressure.available_bytes = budget - used;
        pressure.under_pressure = pressure.available_bytes < 256 * MiB;
        pressure_level_.store(pressure.available_bytes <= 512 * MiB ? 2 : 1);
    }
    under_pressure_hint_.store(pressure.under_pressure);
}
CardMemory::PressureState CardMemory::pressure_state() const { return pressure; }
VkResult CardMemory::allocate(MemClass cls, const VkMemoryAllocateInfo& ai, VkDeviceMemory* out) {
    if (cls == MemClass::Pages && ai.allocationSize > allocation_limit)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out = reinterpret_cast<VkDeviceMemory>(ai.allocationSize); // its size, for vkMapMemory
    return VK_SUCCESS;
}
VkResult CardMemory::allocate_optional(MemClass cls, const VkMemoryAllocateInfo& ai, VkDeviceMemory* out, uint64_t) {
    optional_bytes = ai.allocationSize;
    if (!pressure.valid || pressure.available_bytes < 256 * MiB + ai.allocationSize)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return allocate(cls, ai, out);
}
bool CardMemory::crosses_driver_reserve(uint32_t, uint64_t) const { return false; }
void CardMemory::free(VkDeviceMemory) {}
void CardMemory::free_async(VkDeviceMemory, VkBuffer, std::function<void()>) {}
void AddressDirectory::register_arena_object(const StorageObject&) { std::abort(); }
void AddressDirectory::unregister_arena_range(uint64_t, uint64_t) { std::abort(); }
void AddressDirectory::unregister_arena_mapped_pages(uint64_t, uint64_t) { std::abort(); }
} // namespace host::gfx::memory
namespace host::os {
uint32_t process_id() { return 1; }
void set_current_thread_name(const char*) noexcept {}
} // namespace host::os
namespace diag {
void emit(Site&, uint64_t, const char*, ...) {}
[[noreturn]] void stop(Site&, int, const char*, ...) { std::abort(); }
} // namespace diag

int main() {
    CardMemory card;
    ArenaHeap heap;
    ArenaHeap::Config cfg;
    cfg.device = reinterpret_cast<VkDevice>(1);
    cfg.card = &card;
    cfg.mem_type = 0;
    cfg.fallback_mem_type = 1;
    std::vector<std::function<void()>> retired;
    cfg.defer_destroy = [&](auto fn) { retired.push_back(std::move(fn)); };
    auto reset = [&](uint64_t available) {
        heap.shutdown();
        allocation_limit = UINT64_MAX;
        if (available)
            card.set_heap_probe_for_test([&] { return std::pair{8192 * MiB - available, 8192 * MiB}; });
        else
            card.set_heap_probe_for_test({});
        heap.initialize(cfg);
        heap.add_alias_range(base, 256 * MiB, 0, nullptr);
    };
    auto place = [&](uint64_t offset, uint64_t bytes) { check(heap.place_chunk(base + offset, bytes), "placement"); };
    for (bool cross_class : {false, true}) {
        reset(1024 * MiB); // tight: disable pre-grow, permit occupied next-class holes
        for (size_t i = 0; i < 8; ++i)
            place(4 * i * MiB, 4 * MiB);
        allocation_limit = 4 * MiB + 256;
        place(32 * MiB, 3 * MiB);
        allocation_limit = UINT64_MAX;
        check(heap.stats().block_bytes == 36 * MiB, "pooled VRAM step-down");
        heap.free_range(base + 8 * MiB, 24 * MiB);
        heap.drain_retired();
        check(heap.largest_free() == MiB && heap.pending_free_bytes() == 24 * MiB, "pending spans not reusable");
        for (auto& done : retired)
            done();
        retired.clear();
        const uint64_t size = cross_class ? MiB / 4 : MiB;
        for (uint64_t i = 0; i < MiB; i += size)
            place(35 * MiB + i, size);
        const auto largest = heap.largest_free();
        for (size_t i = 0; i < 6; ++i)
            place((36 + 4 * i) * MiB, 4 * MiB);
        std::printf("cross_class=%d largest=%lu MiB backing=%lu MiB\n", cross_class, largest / MiB,
                    heap.stats().block_bytes / MiB);
        check(largest == 24 * MiB && heap.stats().block_bytes == 36 * MiB, "pack 3/4 before 8/32, no third slab");
    }
    reset(267 * MiB + 256);
    place(0, MiB);
    check(heap.stats().block_bytes == 11 * MiB, "page-rounded room after headroom");
    reset(267 * MiB + 255);
    place(0, MiB);
    check(optional_bytes == 11 * MiB + 256 && heap.stats().block_bytes == 4 * MiB,
          "driver padding over budget steps down to the mandatory minimum");
    reset(128 * MiB);
    place(0, MiB);
    check(heap.stats().block_bytes == 4 * MiB, "minimum demand slab under acute pressure");
    reset(128 * MiB);
    allocation_limit = 0;
    place(0, 9 * MiB);
    check(heap.stats().block_bytes == 16 * MiB && !heap.stats().device_free_bytes, "pooled sysmem fallback");
    reset(0);
    for (size_t i = 0; i < 7; ++i)
        place(4 * i * MiB, 4 * MiB);
    heap.wait_pregrow_idle_for_test();
    check(optional_bytes == 32 * MiB + 256 && heap.stats().blocks == 1, "denied pre-grow cannot drain or spill");

    // Prefault: a block a placement grows has its first span read in on the placing thread and the rest on the grow
    // worker; with prefault off, nothing is read.
    real_mappings = true;
    reset(0);
    PrefaultTotals before = prefault_totals();
    place(0, 4 * MiB);
    heap.wait_pregrow_idle_for_test();
    PrefaultTotals after = prefault_totals();
    check(after.maps == before.maps, "prefault off: nothing read");
    cfg.prefault = true;
    reset(0);
    before = prefault_totals();
    place(0, 4 * MiB); // class 1: a 32 MiB slab, 4 MiB of it for this span
    heap.wait_pregrow_idle_for_test();
    after = prefault_totals();
    std::printf("prefault: maps=%lu bytes=%lu MiB faults=%lu\n", after.maps - before.maps,
                (after.bytes - before.bytes) / MiB, after.faults - before.faults);
    check(heap.stats().block_bytes == 32 * MiB, "one 32 MiB slab");
    check(after.maps - before.maps == 2 && after.bytes - before.bytes == 32 * MiB,
          "span on the placing thread, the rest on the worker, the whole slab once");
    // Anonymous stand-in memory maps a page per fault, so the walk read every page.
    check(after.faults - before.faults >= 32 * MiB / 4096, "every page faulted in");
    place(4 * MiB, 4 * MiB); // fits the slab: no new block, nothing read
    heap.wait_pregrow_idle_for_test();
    check(prefault_totals().maps == after.maps, "no read for a span in an existing block");
    cfg.prefault = false;
    real_mappings = false;
    heap.shutdown();
    std::puts("arena_slab_test: ok");
}
