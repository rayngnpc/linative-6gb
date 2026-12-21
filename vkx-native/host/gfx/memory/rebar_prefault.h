// Prefaulting a new CPU mapping of card memory (ReBAR) before the first copy into it.
//
// amdgpu maps CPU-visible VRAM a page per fault and maps ahead only upward: TTM's fault handler inserts the faulting
// 4 KiB page and the 15 after it (TTM_BO_VM_NUM_PREFAULT), never the pages below. glibc's memcpy walks downward when
// source and destination are 4 KiB-aliased (the same offset in their pages, as page-aligned copies are) and the copy
// is too long for REP MOVSB, so an unfaulted copy takes one fault per 4 KiB where an upward walk takes one per
// 64 KiB. Reading the mapping lowest address first takes the upward count before the copy, on a thread of our
// choosing. MADV_POPULATE_WRITE cannot do it (the kernel refuses it on these VM_PFNMAP|VM_IO mappings), and nothing
// here writes the memory. Measurements and the walk's design: rebar_prefault.cpp.

#pragma once

#include <cstdint>

namespace host::gfx::memory {

constexpr uint64_t kPrefaultPage = 4096;
constexpr uint64_t kPrefaultWindow = 16 * kPrefaultPage; // what one TTM fault maps, from the faulting page up

// Whether a new mapping of memory with these VkMemoryPropertyFlags is prefaulted (Options::rebar_prefault, the host's
// GFX_REBAR_PREFAULT=0 turns it off): DEVICE_LOCAL|HOST_VISIBLE only, on every vendor. The walk's first read finds out
// whether the driver maps lazily; where it does not (NVIDIA) that read is all it costs.
bool rebar_prefault_wanted(bool enabled, uint32_t property_flags) noexcept;

struct PrefaultResult {
    uint64_t pages = 0;   // 4 KiB pages the range covers
    uint64_t reads = 0;   // bytes read
    uint64_t faults = 0;  // minor faults this thread took while reading (0 where the OS gives no per-thread count)
    uint64_t ns = 0;
    bool skipped = false; // the first read took no fault: the mapping was there already, nothing more was read
};

// Reads [base, base + bytes) lowest address first: the first byte, then, if that read faulted, the last page of the
// window that fault mapped; one byte per 64 KiB from there if that page was mapped, else one per 4 KiB page. Never
// writes and takes no lock; callers must not hold a heap's mutex around it (64 MiB of fresh RX 9070 XT memory takes
// about 2.8 ms, nearly all of it the kernel's faults). Where the OS gives no per-thread fault count it stops after
// the first read (skipped).
PrefaultResult prefault_pages(const void* base, uint64_t bytes) noexcept;

// prefault_pages, added to the process totals.
PrefaultResult prefault_mapping(const void* base, uint64_t bytes) noexcept;

// Minor faults this thread has taken so far (getrusage RUSAGE_THREAD); 0 where unavailable.
uint64_t thread_minor_faults() noexcept;

// Process-wide totals for the metrics.gpu_memory line: mappings walked and their bytes, faults and time; skipped
// counts the mappings whose first read found them mapped.
struct PrefaultTotals {
    uint64_t maps = 0;
    uint64_t skipped = 0;
    uint64_t bytes = 0;
    uint64_t faults = 0;
    uint64_t ns = 0;
};
void note_prefault(const PrefaultResult& r) noexcept;
PrefaultTotals prefault_totals() noexcept;

} // namespace host::gfx::memory
