#include "smallblock_check.h"

#include "diag/diag.h"
#include "os/clock.h"
#include "os/file.h"
#include "os/self.h"
#include "os/thread.h"
#include "os/vm.h"
#include "unwind.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
void smallblock_free_check_stub();
void smallblock_alloc_check_stub();

uint64_t smallblock_free_site = 0;
uint64_t smallblock_free_resume = 0;
uint64_t smallblock_alloc_resume = 0;
uint64_t smallblock_alloc_retry = 0;
}

namespace host::app {
namespace {

SmallBlockTestObserver g_test_observer = nullptr;
SmallBlockStopReporter g_stop_reporter = nullptr;
std::atomic<bool> g_trapped{false};

} // namespace

const char* smallblock_trap_reason_name(SmallBlockTrapReason r) noexcept {
    switch (r) {
    case SmallBlockTrapReason::free_header:
        return "free_header";
    case SmallBlockTrapReason::double_free:
        return "double_free";
    case SmallBlockTrapReason::corrupt_head_in_free:
        return "corrupt_head_in_free";
    case SmallBlockTrapReason::alloc_header:
        return "alloc_header";
    case SmallBlockTrapReason::zero_next_offset:
        return "zero_next_offset";
    }
    return "unknown";
}

extern "C" __attribute__((ms_abi)) void smallblock_on_trap(const SmallBlockTrapArgs* args) {
    if (!args)
        return;
    if (g_test_observer) {
        g_test_observer(*args);
        return;
    }

    if (g_trapped.exchange(true, std::memory_order_acq_rel)) {
        os::sleep_ns(5'000'000'000ULL);
        os::exit_now(134);
    }

    const auto reason = static_cast<SmallBlockTrapReason>(args->reason);
    const char* why = smallblock_trap_reason_name(reason);
    const uint64_t ptr = args->ptr;
    const uint64_t slab = ptr & ~uint64_t{0x3fff};
    const uint32_t off = static_cast<uint32_t>(ptr & 0x3fffULL);

    uint64_t hdr = args->hdr;
    if (reason == SmallBlockTrapReason::free_header && slab >= 0x10000ULL)
        os::read_memory(slab, &hdr, sizeof(hdr));
    const uint32_t head_offset = static_cast<uint32_t>(hdr);
    const uint16_t free_count = static_cast<uint16_t>(hdr >> 32);
    const uint32_t new_head_offset = static_cast<uint32_t>(args->new_hdr);
    const uint16_t new_free_count = static_cast<uint16_t>(args->new_hdr >> 32);

    uint16_t block_size = 0;
    uint16_t blocks_per_slab = 0;
    if (slab >= 0x10000ULL)
        os::read_memory(slab + 0x20, &block_size, sizeof(block_size));
    if (block_size == 0 && args->allocator >= 0x10000ULL)
        os::read_memory(args->allocator + 0xb2, &block_size, sizeof(block_size));
    if (args->allocator >= 0x10000ULL)
        os::read_memory(args->allocator + 0xb0, &blocks_per_slab, sizeof(blocks_per_slab));

    GuestContext gc{};
    std::memcpy(gc.gpr, args->gpr, sizeof(gc.gpr));
    gc.rip = args->rip;
    uint64_t stack_lo = 0, stack_hi = 0;
    current_stack_bounds(stack_lo, stack_hi);
    std::vector<uint64_t> frames = backtrace(gc, stack_lo, stack_hi, 48, /*exact_first=*/true);

    const std::string caller_desc =
        frames.size() > 1 ? describe(frames[1]) : (!frames.empty() ? describe(frames[0]) : std::string("?"));

    DIAG_ALWAYS(game_smallblock_corrupt,
                "why=%s slab=0x%" PRIx64 " ptr=0x%" PRIx64 " off=0x%x hdr=0x%016" PRIx64
                " head_offset=0x%x free_count=%u new_hdr=0x%016" PRIx64 " new_head=0x%x new_free=%u"
                " block_size=%u blocks_per_slab=%u alloc=0x%" PRIx64 " caller=\"%s\"",
                why, slab, ptr, static_cast<unsigned>(off), hdr, static_cast<unsigned>(head_offset),
                static_cast<unsigned>(free_count), args->new_hdr, static_cast<unsigned>(new_head_offset),
                static_cast<unsigned>(new_free_count), static_cast<unsigned>(block_size),
                static_cast<unsigned>(blocks_per_slab), args->allocator, caller_desc.c_str());

    char headline[512];
    std::snprintf(headline, sizeof(headline),
                  "STOP: SmallBlock corruption (%s) slab=0x%" PRIx64 " ptr=0x%" PRIx64 " (off=0x%x) hdr=0x%016" PRIx64
                  " (head=0x%x free=%u) new_hdr=0x%016" PRIx64 " (head=0x%x free=%u) block_size=%u alloc=0x%" PRIx64,
                  why, slab, ptr, static_cast<unsigned>(off), hdr, static_cast<unsigned>(head_offset),
                  static_cast<unsigned>(free_count), args->new_hdr, static_cast<unsigned>(new_head_offset),
                  static_cast<unsigned>(new_free_count), static_cast<unsigned>(block_size), args->allocator);

    if (g_stop_reporter) {
        g_stop_reporter(headline, frames);
    } else {
        std::string joined;
        for (size_t i = 0; i < frames.size() && i < 16; ++i) {
            if (i)
                joined += " <- ";
            joined += describe(frames[i]);
        }
        char q[1024];
        DIAG_ALWAYS(run_stack, "source=smallblock frames=%zu text=%s", frames.size(),
                    diag::quote(q, sizeof q, joined.c_str()));
    }
    diag::write_totals();
    os::exit_now(134);
}

void smallblock_set_stop_reporter(SmallBlockStopReporter fn) noexcept {
    g_stop_reporter = fn;
}

void* smallblock_free_check_entry() noexcept {
    return reinterpret_cast<void*>(&smallblock_free_check_stub);
}

void* smallblock_alloc_check_entry() noexcept {
    return reinterpret_cast<void*>(&smallblock_alloc_check_stub);
}

bool smallblock_on_free_check_applied(const PatchSite& p, std::string&) {
    smallblock_free_site = p.site;
    smallblock_free_resume = p.resume;
    return true;
}

bool smallblock_on_alloc_check_applied(const PatchSite& p, std::string& err) {
    uint64_t retry = 0;
    if (!p.target("retry", retry, err))
        return false;
    smallblock_alloc_resume = p.resume;
    smallblock_alloc_retry = retry;
    return true;
}

void smallblock_check_bind_for_test(uint64_t free_site, uint64_t free_resume, uint64_t alloc_resume,
                                    uint64_t alloc_retry, SmallBlockTestObserver observer) noexcept {
    smallblock_free_site = free_site;
    smallblock_free_resume = free_resume;
    smallblock_alloc_resume = alloc_resume;
    smallblock_alloc_retry = alloc_retry;
    g_test_observer = observer;
}

} // namespace host::app
