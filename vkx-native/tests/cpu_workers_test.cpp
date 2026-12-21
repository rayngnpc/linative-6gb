// cpu.workers: the automatic worker counts vkx picks for a host's hardware thread count.
#include "gfx/memory/memcpy_worker_pool.h"
#include "gfx/pipeline_scheduler.h"

#include <cstdio>
#include <thread>

using host::gfx::boot_workers_for;
using host::gfx::play_workers_for;
using host::gfx::play_workers_for_ccd;
using host::gfx::memory::memcpy_workers_for;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
bool plan(unsigned hw, size_t boot, size_t play, size_t memcpy) {
    return boot_workers_for(hw) == boot && play_workers_for(hw) == play && memcpy_workers_for(hw) == memcpy;
}
} // namespace

int main() {
    expect(plan(0, 4, 2, 4), "unknown thread count");
    expect(plan(4, 4, 2, 1), "4 threads");
    expect(plan(8, 4, 2, 2), "8 threads (8 cores, SMT off)");
    expect(plan(12, 6, 2, 3), "12 threads");
    expect(plan(16, 8, 2, 4), "16 threads");
    expect(plan(24, 12, 3, 6), "24 threads");
    expect(plan(32, 14, 4, 6), "32 threads");
    expect(plan(64, 14, 4, 6), "64 threads");
    expect(play_workers_for_ccd(16) == 4 && play_workers_for_ccd(8) == 2 && play_workers_for_ccd(4) == 2,
           "background CCD play workers");
    expect(host::gfx::PipelineScheduler::default_boot_workers() ==
               boot_workers_for(std::thread::hardware_concurrency()),
           "default_boot_workers follows the table");
    if (failures == 0)
        std::puts("cpu_workers_test: ok");
    return failures == 0 ? 0 : 1;
}
