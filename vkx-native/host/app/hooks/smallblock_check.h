#pragma once

// Opt-in diagnostic trap for sysMemSmallBlockAllocator freelist corruption (0x14540abb0 Free, 0x144dac530 Allocate).
// Applied ONLY when HOST_SMALLBLOCK_CHECK=1 or --checking is enabled (zero overhead when disabled).
//
// Catches all 3 corruption paths before a slab header is overwritten:
//   - free_header:         SmallBlock::Free called with (ptr & 0x3fff) < 0x30 (e.g. freeing slab + 0)
//   - double_free:         SmallBlock::Free called when free_count > 0 && head_offset == (ptr & 0x3fff)
//   - corrupt_head_in_free:SmallBlock::Free observes free_count > 0 && head_offset < 0x30
//   - alloc_header:        SmallBlock::Allocate CAS pops head_offset < 0x30 while free_count > 0
//   - zero_next_offset:    SmallBlock::Allocate CAS installs new_head_offset < 0x30 while new_free_count > 0
//                          (UAF zeroed *(uint32_t*)freed_block while free_count >= 2)

#include "patch_site.h"

#include <cstdint>
#include <string>
#include <vector>

namespace host::app {

enum class SmallBlockTrapReason : uint32_t {
    free_header = 1,
    double_free = 2,
    corrupt_head_in_free = 3,
    alloc_header = 4,
    zero_next_offset = 5,
};

struct SmallBlockTrapArgs {
    uint64_t gpr[16];
    uint64_t rip;
    uint64_t allocator;
    uint64_t ptr;
    uint64_t hdr;
    uint64_t new_hdr;
    uint32_t reason;
    uint32_t pad;
};
static_assert(sizeof(SmallBlockTrapArgs) == 0xb0, "must match smallblock_check_stubs.S offsets");

void* smallblock_free_check_entry() noexcept;
void* smallblock_alloc_check_entry() noexcept;

bool smallblock_on_free_check_applied(const PatchSite& p, std::string& err);
bool smallblock_on_alloc_check_applied(const PatchSite& p, std::string& err);

const char* smallblock_trap_reason_name(SmallBlockTrapReason r) noexcept;

// Registers the host stop reporter (runlog_claim_stop + runlog_report_here) so smallblock_check stays decoupled from
// runlog in unit tests.
using SmallBlockStopReporter = void (*)(const char* headline, const std::vector<uint64_t>& frames);
void smallblock_set_stop_reporter(SmallBlockStopReporter fn) noexcept;

// Unit-test hooks: bind resume/retry targets without loading the executable and intercept traps without exiting.
using SmallBlockTestObserver = void (*)(const SmallBlockTrapArgs& args);
void smallblock_check_bind_for_test(uint64_t free_site, uint64_t free_resume, uint64_t alloc_resume,
                                    uint64_t alloc_retry, SmallBlockTestObserver observer) noexcept;

} // namespace host::app
