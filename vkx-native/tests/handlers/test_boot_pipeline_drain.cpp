// Ported from the shared port's host/app/tests/test_boot_pipeline_drain.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline patch-binding and synthetic guest ABI test for `graphics.boot-pipeline-drain`
// (host/app/src/boot_pipeline_drain.{h,cpp}, boot_pipeline_drain_stub.S).
// Verifies:
// 1. TOML patch parses cleanly and binds uniquely on title.exe with exact decoded RVAs
//    (pipeline_cache_dispatch = 0x0938790, watchdog_leave_scope = 0x0b5b6f0) when the exe is present.
// 2. Executing boot_pipeline_drain_stub under an exact 0xa8-byte guest frame replays
//    gfxPipelineCache_Dispatch(4, NULL), then calls boot_pipeline_drain_wait(), then calls
//    sysWatchdog_LeaveScope(), and returns cleanly with all callee-saved GPRs and XMM6-15 preserved.

#include "boot_pipeline_drain.h"
#include "vkx_rules.h"
#include "test_support/check.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void boot_pipeline_drain_stub();
}

namespace {

std::vector<int> g_call_order;
uint32_t g_dispatch_mode = 0;
uint64_t g_dispatch_desc = UINT64_MAX;

extern "C" __attribute__((ms_abi)) uint64_t fake_pipeline_cache_dispatch(uint32_t mode, void* desc) {
    g_call_order.push_back(1);
    g_dispatch_mode = mode;
    g_dispatch_desc = reinterpret_cast<uintptr_t>(desc);
    return 0;
}

extern "C" __attribute__((ms_abi)) void fake_watchdog_leave_scope() {
    g_call_order.push_back(3);
}

// Simulates gfxPipelineCache_LoadShaderGroupAndDrain's frame (`sub rsp, 0xa8`) and jumps into
// boot_pipeline_drain_stub (which executes `add rsp, 0xa8; ret` directly back to our caller).
__attribute__((naked, ms_abi)) uint64_t invoke_boot_drain_stub_in_guest_frame() {
    __asm__ volatile("sub $0xa8, %%rsp\n\t"
                     "jmp boot_pipeline_drain_stub\n\t" ::
                         : "memory");
}

void test_stub_replay_and_abi() {
    g_call_order.clear();
    g_dispatch_mode = 0;
    g_dispatch_desc = UINT64_MAX;

    host::app::boot_pipeline_drain_set_targets_for_test(reinterpret_cast<uint64_t>(&fake_pipeline_cache_dispatch),
                                                        reinterpret_cast<uint64_t>(&fake_watchdog_leave_scope));
    host::app::boot_pipeline_drain_set_handler_for_test([] { g_call_order.push_back(2); });

    const uint64_t calls_before = host::app::boot_pipeline_drain_calls();
    // Preserve callee-saved GPRs and XMM6-15 across the synthetic guest call to verify stack/ABI discipline.
    uint64_t rbx_out = 0, r12_out = 0, r15_out = 0;
    __asm__ volatile("mov $0x1122334455667788, %%rbx\n\t"
                     "mov $0x2233445566778899, %%r12\n\t"
                     "mov $0x33445566778899aa, %%r15\n\t"
                     "sub $32, %%rsp\n\t"
                     "call *%3\n\t"
                     "add $32, %%rsp\n\t"
                     "mov %%rbx, %0\n\t"
                     "mov %%r12, %1\n\t"
                     "mov %%r15, %2\n\t"
                     : "=m"(rbx_out), "=m"(r12_out), "=m"(r15_out)
                     : "r"(&invoke_boot_drain_stub_in_guest_frame)
                     : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "rbx", "r12", "r15", "cc", "memory");

    host::app::boot_pipeline_drain_set_handler_for_test({});

    const std::vector<int> want_order = {1, 2, 3};
    const bool ok = (g_call_order == want_order) && g_dispatch_mode == 4u && g_dispatch_desc == 0u &&
                    host::app::boot_pipeline_drain_calls() == calls_before + 1 && rbx_out == 0x1122334455667788ull &&
                    r12_out == 0x2233445566778899ull && r15_out == 0x33445566778899aaull;
    host::test::report("boot_pipeline_drain_stub_replays_dispatch_wait_leave_scope", ok,
                       "order_len=" + std::to_string(g_call_order.size()) + " mode=" + std::to_string(g_dispatch_mode));
}

void test_patch_binds_on_exe(const std::string& patches_dir, const std::string& exe_path) {
    vkx_test::skipped("test_boot_pipeline_drain: test_patch_binds_on_exe", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_stub_replay_and_abi();
    if (argc >= 2)
        test_patch_binds_on_exe(argv[1], argc >= 3 ? argv[2] : "");
    return host::test::failures() == 0 ? 0 : 1;
}
