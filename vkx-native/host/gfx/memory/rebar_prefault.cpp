// Prefaulting new ReBAR mappings (rebar_prefault.h).
//
// Measured with tools/rebar_prefault_bench.cpp: a fresh 64 MiB DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT block per
// run, median of 7, Ryzen 9 9950X3D2, glibc 2.44, Linux 7.3. Faults are getrusage(RUSAGE_THREAD) minor faults on the
// copying thread; times in ms. "4 KiB walk" reads one byte of every page first, "64 KiB walk" is prefault_pages().
//
//   RX 9070 XT, RADV 26.3.2 (amdgpu)       no prefault      4 KiB walk          64 KiB walk
//                                          faults  copy     walk   + copy       walk   + copy
//   memcpy 64 MiB, page-aligned             16384  36.7     14.8    20.1        2.8     7.9    (downward)
//   memcpy 1 MiB pieces, page-aligned       15439  34.6     14.2    19.5        2.7     8.1    (downward)
//   memcpy 256 KiB pieces, dst-src = 64     12510  29.7     14.6    20.0        2.8     8.1    (downward)
//   memcpy 256 KiB pieces, dst-src = 2048    1021   6.7     14.7    19.8        2.8     7.8
//   memcpy 64 KiB pieces, page-aligned       1039   6.9     14.4    19.5        2.8     8.0    (REP MOVSB)
//   memset 64 MiB, then 64 KiB pieces        1024   9.6     13.6    21.4        2.7    10.4
//   16 KiB every 1 MiB                        256   0.6     13.4    13.5        2.7     2.8
//
// Either walk takes 1,024 faults (TTM maps 16 pages per fault, from the faulting page up) and leaves the copy none.
// The 4 KiB walk spends 11 ms more on 15,360 uncached reads of pages already mapped; the 64 KiB walk skips them.
// A walk pays off on the copying thread itself only when the copy would walk downward (36.7 against 7.9 ms); for an
// upward copy it costs about 1 ms per 64 MiB there, so a block is read in where its first copy is about to happen or
// off the title's threads, and the demand chunks (memset first, which walks up) are not read in at all.
//
//   RTX 5090, NVIDIA 620.85.02: no fault in any case, with or without a walk (the driver fills the page table when
//   the memory is mapped). The 4 KiB walk adds 10-11 ms of uncached reads; prefault_pages() stops after its first
//   read, 1-2 us.
//
// MADV_POPULATE_READ and MADV_POPULATE_WRITE fail with EINVAL on both cards' mappings (VM_PFNMAP|VM_IO).

#include "gfx/memory/rebar_prefault.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>

#ifdef __linux__
#include <sys/resource.h>
#endif

namespace host::gfx::memory {

namespace {

struct Totals {
    std::atomic<uint64_t> maps{0};
    std::atomic<uint64_t> skipped{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> faults{0};
    std::atomic<uint64_t> ns{0};
};
Totals g_totals;

uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline void touch(uintptr_t a) noexcept {
    (void)*reinterpret_cast<const volatile uint8_t*>(a);
}

} // namespace

bool rebar_prefault_wanted(bool enabled, uint32_t property_flags) noexcept {
    constexpr uint32_t kRebar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    return enabled && (property_flags & kRebar) == kRebar;
}

uint64_t thread_minor_faults() noexcept {
#ifdef __linux__
    rusage ru{};
    if (getrusage(RUSAGE_THREAD, &ru) == 0)
        return static_cast<uint64_t>(ru.ru_minflt);
#endif
    return 0;
}

PrefaultResult prefault_pages(const void* base, uint64_t bytes) noexcept {
    PrefaultResult r;
    if (!base || !bytes)
        return r;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + bytes;
    const uintptr_t first = lo & ~(kPrefaultPage - 1);
    r.pages = (((hi + kPrefaultPage - 1) & ~(kPrefaultPage - 1)) - first) / kPrefaultPage;
    const uint64_t t0 = now_ns();
    const uint64_t f0 = thread_minor_faults();
    touch(lo);
    r.reads = 1;
    const uint64_t f1 = thread_minor_faults();
    if (f1 == f0) {
        // Mapped already: the driver filled the page table at map time, or someone touched it first.
        r.skipped = true;
        r.ns = now_ns() - t0;
        return r;
    }
    // Did that fault map the whole window above it? Read its last page and see.
    uint64_t stride = kPrefaultWindow;
    const uintptr_t probe = first + kPrefaultWindow - kPrefaultPage;
    if (probe < hi) {
        touch(probe);
        ++r.reads;
        if (thread_minor_faults() != f1)
            stride = kPrefaultPage;
    }
    for (uintptr_t a = first + stride; a < hi; a += stride) {
        touch(a);
        ++r.reads;
    }
    r.faults = thread_minor_faults() - f0;
    r.ns = now_ns() - t0;
    return r;
}

void note_prefault(const PrefaultResult& r) noexcept {
    if (!r.reads)
        return;
    if (r.skipped) {
        g_totals.skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_totals.maps.fetch_add(1, std::memory_order_relaxed);
    g_totals.bytes.fetch_add(r.pages * kPrefaultPage, std::memory_order_relaxed);
    g_totals.faults.fetch_add(r.faults, std::memory_order_relaxed);
    g_totals.ns.fetch_add(r.ns, std::memory_order_relaxed);
}

PrefaultResult prefault_mapping(const void* base, uint64_t bytes) noexcept {
    const PrefaultResult r = prefault_pages(base, bytes);
    note_prefault(r);
    return r;
}

PrefaultTotals prefault_totals() noexcept {
    PrefaultTotals t;
    t.maps = g_totals.maps.load(std::memory_order_relaxed);
    t.skipped = g_totals.skipped.load(std::memory_order_relaxed);
    t.bytes = g_totals.bytes.load(std::memory_order_relaxed);
    t.faults = g_totals.faults.load(std::memory_order_relaxed);
    t.ns = g_totals.ns.load(std::memory_order_relaxed);
    return t;
}

} // namespace host::gfx::memory
