// Ported from the shared port's host/app/tests/test_range_e_publish_gpu_flag.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline patch-binding and synthetic guest ABI test for `graphics.range_e_publish_gpu_flag`
// (host/app/src/range_e_publish_gpu_flag.{h,cpp}, range_e_publish_gpu_flag_stub.S).
//
// Proves:
// 1. `graphics.range_e_publish_gpu_flag.toml` parses cleanly and binds uniquely on `title.exe` at
//    `0x14044b6b0` decoding `flag_cell_ptr` (RVA 0x75e75d0) and `generation` (RVA 0x6891a00).
// 2. Executing `range_e_publish_gpu_flag_stub` replays `*gfx_gpu_flag_cell = g_GfxRangeEGpuFlagGeneration`, calls
//    `range_e_publish_gpu_flag_host(cell_va, generation)` strictly AFTER the store, preserves callee-saved registers,
//    and handles `gfx_gpu_flag_cell == NULL` as a clean no-op without calling the host handler.

#include "vkx_rules.h"
#include "range_e_publish_gpu_flag.h"
#include "test_support/check.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void range_e_publish_gpu_flag_stub();
void gpu_sync_alloc_cell_stub();
__attribute__((ms_abi)) uint64_t range_e_test_call_publish_stub();
__attribute__((ms_abi)) void range_e_test_call_alloc_cell_stub(void* fake_sync, void* name_table, uint64_t* rbx_out,
                                                               uint64_t* rsi_out);
}

// Out-of-line MS-ABI test harnesses so the compiler cannot address local "=m" outputs off a frame base pointer (%rbx)
// that the test intentionally overwrites with a sentinel before calling the stub.
__asm__(".text\n"
        ".globl range_e_test_call_publish_stub\n"
        ".p2align 4\n"
        "range_e_test_call_publish_stub:\n"
        "  push %rbx\n"
        "  sub $32, %rsp\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  call range_e_publish_gpu_flag_stub\n"
        "  mov %rbx, %rax\n"
        "  add $32, %rsp\n"
        "  pop %rbx\n"
        "  ret\n"
        ".globl range_e_test_call_alloc_cell_stub\n"
        ".p2align 4\n"
        "range_e_test_call_alloc_cell_stub:\n"
        // MS-ABI: rcx=fake_sync, rdx=name_table, r8=rbx_out, r9=rsi_out
        "  push %rbx\n"
        "  push %rsi\n"
        "  push %r12\n"
        "  push %r13\n"
        "  sub $8, %rsp\n"
        "  mov %r8, %r12\n"
        "  mov %r9, %r13\n"
        "  mov %rdx, %r9\n"
        "  mov $0x12345678, %r8d\n"
        "  mov $19, %r11\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  movabs $0x5566778899aabbcc, %rsi\n"
        // Simulate entry at gfxGpuSync_AllocCell+0x52: rsi was pushed at function prologue;
        // gpu_sync_alloc_cell_stub finishes with `pop %rsi; ret` directly to 1f.
        "  lea 1f(%rip), %rax\n"
        "  push %rax\n"
        "  push %rsi\n"
        "  jmp gpu_sync_alloc_cell_stub\n"
        "1:\n"
        "  mov %rbx, (%r12)\n"
        "  mov %rsi, (%r13)\n"
        "  add $8, %rsp\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rsi\n"
        "  pop %rbx\n"
        "  ret\n");

namespace {

uint64_t call_stub_preserving_rbx() {
    return range_e_test_call_publish_stub();
}

void test_stub_abi_and_order() {
    uint64_t cell = 0;
    uint64_t cell_va = reinterpret_cast<uint64_t>(&cell);
    uint64_t gen = 42;
    uint64_t seen_cell_va = 0;
    uint64_t seen_gen = 0;
    uint64_t cell_value_at_host_call = 0;

    host::app::range_e_publish_gpu_flag_set_targets_for_test(reinterpret_cast<uint64_t>(&cell_va),
                                                             reinterpret_cast<uint64_t>(&gen));
    host::app::range_e_publish_gpu_flag_set_handler_for_test([&](uint64_t cva, uint64_t g) {
        seen_cell_va = cva;
        seen_gen = g;
        cell_value_at_host_call = *reinterpret_cast<const volatile uint64_t*>(cva);
    });

    const uint64_t calls_before = host::app::range_e_publish_gpu_flag_calls();
    const uint64_t rbx_out = call_stub_preserving_rbx();
    const bool store_and_call_ok =
        (cell == 42) && (seen_cell_va == cell_va) && (seen_gen == 42) && (cell_value_at_host_call == 42) &&
        (host::app::range_e_publish_gpu_flag_calls() == calls_before + 1) && (rbx_out == 0x1122334455667788ull);

    // Null cell pointer must skip both the store and the host callback.
    cell_va = 0;
    gen = 99;
    const uint64_t calls_mid = host::app::range_e_publish_gpu_flag_calls();
    const uint64_t rbx_null = call_stub_preserving_rbx();
    const bool null_noop_ok =
        (host::app::range_e_publish_gpu_flag_calls() == calls_mid) && (rbx_null == 0x1122334455667788ull);

    host::app::range_e_publish_gpu_flag_set_handler_for_test({});
    host::app::range_e_publish_gpu_flag_set_targets_for_test(0, 0);

    char buf[160];
    std::snprintf(buf, sizeof buf, "cell=%llu seen_gen=%llu at_call=%llu calls=%llu null_noop=%d",
                  static_cast<unsigned long long>(cell), static_cast<unsigned long long>(seen_gen),
                  static_cast<unsigned long long>(cell_value_at_host_call),
                  static_cast<unsigned long long>(host::app::range_e_publish_gpu_flag_calls() - calls_before),
                  int(null_noop_ok));
    host::test::report("range_e_publish_gpu_flag_stub_stores_then_publishes", store_and_call_ok && null_noop_ok, buf);
}

void test_alloc_cell_stub_abi() {
    alignas(64) uint64_t cells[128]{};
    cells[19] = 0xDEADBEEFull;
    uint64_t cells_base = reinterpret_cast<uint64_t>(cells);
    uint32_t name_table[128]{};
    struct FakeSync {
        uint8_t pad[0x50];
        uint64_t sync_cell;
    } fake_sync{};

    uint32_t seen_idx = UINT32_MAX;
    uint64_t seen_va = 0;
    host::app::gpu_sync_alloc_cell_set_target_for_test(reinterpret_cast<uint64_t>(&cells_base));
    host::app::gpu_sync_alloc_cell_set_handler_for_test([&](uint32_t idx, uint64_t va) {
        seen_idx = idx;
        seen_va = va;
        if (va)
            *reinterpret_cast<uint64_t*>(va) = 0;
    });

    const uint64_t calls_before = host::app::gpu_sync_alloc_cell_calls();
    uint64_t rbx_out = 0;
    uint64_t rsi_out = 0;
    // Simulate entry at gfxGpuSync_AllocCell+0x52: rsi was pushed at function prologue,
    // rcx = &fake_sync, r8d = 0x12345678, r9 = name_table, r11 = 19.
    range_e_test_call_alloc_cell_stub(&fake_sync, name_table, &rbx_out, &rsi_out);

    host::app::gpu_sync_alloc_cell_set_handler_for_test({});
    host::app::gpu_sync_alloc_cell_set_target_for_test(0);

    const uint64_t want_va = reinterpret_cast<uint64_t>(&cells[19]);
    const bool ok = (seen_idx == 19u) && (seen_va == want_va) && (cells[19] == 0u) &&
                    (fake_sync.sync_cell == want_va) && (name_table[19] == 0x12345678u) &&
                    (host::app::gpu_sync_alloc_cell_calls() == calls_before + 1) &&
                    (rbx_out == 0x1122334455667788ull) && (rsi_out == 0x5566778899aabbccull);
    host::test::report("gpu_sync_alloc_cell_stub_replays_and_notifies", ok,
                       "idx=" + std::to_string(seen_idx) + " cell=" + std::to_string(cells[19]));
}

void test_patch_binds_on_exe(const std::string& patches_dir, const std::string& exe_path) {
    vkx_test::skipped("test_range_e_publish_gpu_flag: test_patch_binds_on_exe", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_stub_abi_and_order();
    test_alloc_cell_stub_abi();
    if (argc >= 2)
        test_patch_binds_on_exe(argv[1], argc >= 3 ? argv[2] : "");
    return host::test::failures() == 0 ? 0 : 1;
}
