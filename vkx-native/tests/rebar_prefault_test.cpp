// The ReBAR prefault walk (gfx/memory/rebar_prefault.h) on stand-in mappings, no device. Read-only mappings with
// inaccessible pages around them, so a write or a read outside the range kills the test.
//   - A shared file mapping faults like TTM: each fault maps the 64 KiB window from the faulting page up (the
//     kernel's fault-around, 64 KiB by default), so the walk reads one byte per 64 KiB.
//   - Anonymous memory maps one page per fault: the probe sees it and the walk reads every 4 KiB page.
//   - Memory already mapped is left after one read.
// Either way every page is mapped afterwards. The fault behaviour of real card mappings is
// tools/rebar_prefault_bench.cpp.
#include "gfx/memory/rebar_prefault.h"

#include <vulkan/vulkan.h>

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace host::gfx::memory;

static int failures = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}

static void show(const char* what, const PrefaultResult& r) {
    std::printf("     %s: pages=%llu reads=%llu faults=%llu skipped=%d ns=%llu\n", what,
                static_cast<unsigned long long>(r.pages), static_cast<unsigned long long>(r.reads),
                static_cast<unsigned long long>(r.faults), int(r.skipped), static_cast<unsigned long long>(r.ns));
}

// Faults taken reading one byte of every page of [p, p + bytes): 0 when the walk mapped them all.
static uint64_t faults_touching_every_page(const uint8_t* p, uint64_t bytes) {
    const uint64_t f0 = thread_minor_faults();
    for (uint64_t o = 0; o < bytes; o += kPrefaultPage)
        (void)*reinterpret_cast<const volatile uint8_t*>(p + o);
    return thread_minor_faults() - f0;
}

// A 64 KiB-aligned, read-only window of `pages` pages with PROT_NONE around it.
struct Window {
    uint8_t* reserve = nullptr;
    uint64_t reserve_bytes = 0;
    uint8_t* body = nullptr;
};
static Window reserve_window(uint64_t pages) {
    Window w;
    w.reserve_bytes = pages * kPrefaultPage + 3 * kPrefaultWindow;
    void* r = mmap(nullptr, w.reserve_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED)
        return w;
    w.reserve = static_cast<uint8_t*>(r);
    const uintptr_t aligned =
        (reinterpret_cast<uintptr_t>(w.reserve) + 2 * kPrefaultWindow - 1) & ~(kPrefaultWindow - 1);
    w.body = reinterpret_cast<uint8_t*>(aligned);
    return w;
}

int main() {
    constexpr uint64_t kPages = 256; // 1 MiB

    // ---- fault-around: a shared memfd mapping whose pages are in the page cache.
    {
        Window w = reserve_window(kPages);
        const int fd = memfd_create("rebar_prefault_test", 0);
        bool ok = w.body && fd >= 0 && ftruncate(fd, kPages * kPrefaultPage) == 0;
        std::vector<uint8_t> page(kPrefaultPage, 0x5a);
        for (uint64_t i = 0; ok && i < kPages; ++i)
            ok = pwrite(fd, page.data(), page.size(), static_cast<off_t>(i * kPrefaultPage)) ==
                 static_cast<ssize_t>(page.size());
        ok = ok && mmap(w.body, kPages * kPrefaultPage, PROT_READ, MAP_SHARED | MAP_FIXED, fd, 0) == w.body;
        expect(ok, "fault-around stand-in mapped");
        if (ok) {
            const PrefaultResult r = prefault_pages(w.body, kPages * kPrefaultPage);
            show("fault-around", r);
            expect(!r.skipped && r.pages == kPages, "walked all 256 pages");
            expect(r.reads == 2 + (kPages / 16 - 1), "one read per 64 KiB, plus the window probe");
            expect(r.faults == kPages / 16, "one fault per 64 KiB");
            expect(faults_touching_every_page(w.body, kPages * kPrefaultPage) == 0, "every page mapped after");
        }
        if (fd >= 0)
            close(fd);
        if (w.reserve)
            munmap(w.reserve, w.reserve_bytes);
    }

    // ---- one page per fault: anonymous memory (read faults map the zero page; no fault-around).
    {
        Window w = reserve_window(kPages);
        bool ok = w.body && mprotect(w.body, kPages * kPrefaultPage, PROT_READ) == 0;
        if (ok)
            (void)madvise(w.body, kPages * kPrefaultPage, MADV_NOHUGEPAGE);
        expect(ok, "page-per-fault stand-in mapped");
        if (ok) {
            // From an unaligned address to an unaligned end: every page the range overlaps, none past it.
            const PrefaultResult r = prefault_pages(w.body + 100, kPages * kPrefaultPage - 200);
            show("page per fault", r);
            expect(!r.skipped && r.pages == kPages, "an unaligned range covers its 256 pages");
            expect(r.reads == kPages + 1, "the probe faults, so one read per 4 KiB (the probe page twice)");
            expect(r.faults == kPages, "one fault per page");
            expect(faults_touching_every_page(w.body, kPages * kPrefaultPage) == 0, "every page mapped after");

            // Mapped already: one read and out.
            const PrefaultResult again = prefault_pages(w.body, kPages * kPrefaultPage);
            show("mapped already", again);
            expect(again.skipped && again.reads == 1 && again.faults == 0, "a mapped range is left after one read");

            const PrefaultResult tiny = prefault_pages(w.body + kPages * kPrefaultPage - 1, 1);
            expect(tiny.pages == 1 && tiny.reads == 1, "the last byte alone");
        }
        if (w.reserve)
            munmap(w.reserve, w.reserve_bytes);
    }

    expect(prefault_pages(nullptr, kPrefaultPage).reads == 0, "nothing for a null base");
    expect(prefault_pages(reinterpret_cast<const void*>(0x1000), 0).reads == 0, "nothing for an empty range");

    // ---- totals: a skipped mapping counts apart, a walked one adds its bytes, faults and time.
    const PrefaultTotals t0 = prefault_totals();
    PrefaultResult walked{};
    walked.pages = 16;
    walked.reads = 2;
    walked.faults = 1;
    walked.ns = 1000;
    note_prefault(walked);
    PrefaultResult skipped{};
    skipped.pages = 16;
    skipped.reads = 1;
    skipped.skipped = true;
    note_prefault(skipped);
    const PrefaultTotals t1 = prefault_totals();
    expect(t1.maps == t0.maps + 1 && t1.skipped == t0.skipped + 1 && t1.bytes == t0.bytes + 16 * kPrefaultPage &&
               t1.faults == t0.faults + 1 && t1.ns == t0.ns + 1000,
           "totals add up");

    // ---- which memory.
    constexpr uint32_t rebar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr uint32_t sysmem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    expect(rebar_prefault_wanted(true, rebar), "device-local host-visible memory");
    expect(!rebar_prefault_wanted(true, sysmem), "not system memory");
    expect(!rebar_prefault_wanted(true, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "not memory the CPU cannot map");
    expect(!rebar_prefault_wanted(false, rebar), "not when turned off");

    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
