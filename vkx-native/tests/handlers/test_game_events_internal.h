// Ported from the shared port's host/app/tests/test_game_events_internal.h by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Shared test helpers, synthetic MS-ABI runner declarations, and split-suite entry points for app_game_events_test.
#pragma once

#include "test_support/check.h"

#include "diag/diag.h"
#include "game_events.h"
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/range_c_shadow.h"
#include "vkx_rules.h"
#include "os/clock.h"
#include "os/vm.h"
#include "slot2_demand.h"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace host::app {
void game_events_set_clock_t0_ns(uint64_t t0_ns) noexcept;
uint64_t game_events_elapsed_us() noexcept;
bool game_events_asset_trace_enabled() noexcept;
void game_events_observe_ds_enqueue(uint64_t options, uint64_t dest_va, uint64_t dest_size, uint64_t file_offset,
                                    uint64_t enqueue_us) noexcept;
} // namespace host::app

namespace game_events_test {

namespace fs = std::filesystem;

inline bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

struct Xmm {
    uint64_t lo, hi;
    bool operator==(const Xmm& o) const { return lo == o.lo && hi == o.hi; }
};

// Captured CPU state written by our synthetic guest wrappers before/after jumping through each adapter.
struct RegState {
    uint64_t rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rflags;
    uint64_t extra0, extra1;
    Xmm xmm[16];
};

inline bool xmm_equal(const RegState& a, const RegState& b, int& bad_idx) {
    for (int i = 0; i < 16; ++i) {
        if (!(a.xmm[i] == b.xmm[i])) {
            bad_idx = i;
            return false;
        }
    }
    return true;
}

inline void init_sentinels(RegState& s) {
    s.rax = 0x1111222233334444ull;
    s.rbx = 0x2222333344445555ull;
    s.rcx = 0x3333444455556666ull;
    s.rdx = 0x4444555566667777ull;
    s.rsi = 0x5555666677778888ull;
    s.rdi = 0x6666777788889999ull;
    s.rbp = 0x777788889999aaaaull;
    s.rsp = 0;
    s.r8 = 0x88889999aaaabbbbull;
    s.r9 = 0x9999aaaabbbbccccull;
    s.r10 = 0xaaaabbbbccccddddull;
    s.r11 = 0xbbbbccccddddeeeeull;
    s.r12 = 0xccccddddeeeeffffull;
    s.r13 = 0xddddeeeeffff0001ull;
    s.r14 = 0xeeeeffff00010002ull;
    s.r15 = 0xffff000100020003ull;
    s.rflags = 0x8d5; // CF=1, PF=1, AF=1, ZF=0, SF=1, OF=1 (mask 0x8d5)
    s.extra0 = 0;
    s.extra1 = 0;
    for (int i = 0; i < 16; ++i)
        s.xmm[i] = {0x1000000000000000ull + uint64_t(i) * 0x0101010101010101ull,
                    0xa000000000000000ull + uint64_t(i) * 0x0202020202020202ull};
}

// 6. range_e_suffix_redirect: mid-function `jmp` site at 0x140cc85a3 with [rsp+0x38], [rsp+0x70], [rsp+0xb0] slots.
struct RangeESuffixSlots {
    uint64_t slot38 = 0;
    uint64_t slot70 = 0;
    uint64_t slotb0 = 0;
};

void run_sink_and_arena_checks(const fs::path& patch_dir, const fs::path& game_exe);
void run_descriptor_and_streaming_checks(const fs::path& patch_dir);
void run_checking_and_suffix_checks(const fs::path& patch_dir, const fs::path& game_exe);
void run_slot2_demand_checks(const fs::path& patch_dir, const fs::path& game_exe);

} // namespace game_events_test

extern "C" {
extern uint64_t host_mem_subpage_alloc_enter_resume;
extern uint64_t host_mem_subpage_alloc_op_resume;
extern uint64_t host_mem_subpage_find_pt_addr;
extern uint64_t host_mem_subpage_find_head;
extern uint64_t host_mem_subpage_find_unlinked;
extern uint64_t host_mem_subpage_find_not_found;
extern uint64_t host_mem_subpage_free_pt_addr;
extern uint64_t host_mem_subpage_free_op_resume;
extern uint64_t host_ge_cpu_map_unmap_resume;
extern uint64_t host_ge_cpu_map_unmap_bink_start;
extern uint64_t host_ge_cpu_map_unmap_bink_end;
__attribute__((ms_abi)) void host_ge_desc_table_build_gfx(uint64_t ctx_off, const uint8_t* layout,
                                                          uint64_t wc_dst) noexcept;
__attribute__((ms_abi)) void host_ge_desc_table_build_cmp(uint64_t ctx_off, const uint8_t* layout,
                                                          uint64_t wc_dst) noexcept;
__attribute__((ms_abi)) void host_ge_pass_desc_update_raw_srv(const uint8_t* table, uint32_t binding_handle,
                                                              uint64_t buffer_cpu) noexcept;
__attribute__((ms_abi)) void host_ge_range_a_freelist_init(uint64_t count) noexcept;
__attribute__((ms_abi)) void host_ge_range_a_freelist_alloc(uint64_t* out_slot) noexcept;
__attribute__((ms_abi)) void host_ge_range_a_freelist_free(uint64_t slot_va) noexcept;
__attribute__((ms_abi)) void host_ge_on_range_e_layout() noexcept;
__attribute__((ms_abi)) uint64_t host_ge_range_e_suffix_offset(uint64_t ptr) noexcept;
__attribute__((ms_abi)) void host_ge_on_placed_chunks(const uint8_t* map, uint64_t return_pc) noexcept;
__attribute__((ms_abi)) void host_ge_on_cpu_map_unmap(const uint8_t* rec, uint64_t return_pc) noexcept;

// Synthetic guest runners defined in test_game_events.cpp.
extern void* g_test_adapter;
extern game_events_test::RegState* g_test_out;
extern uint64_t g_test_entry_rsp;
extern uint64_t g_test_ret_pc;

extern void test_placed_resume();
extern void test_placed_after_call();
__attribute__((sysv_abi)) void test_run_placed_chunks(const game_events_test::RegState* in,
                                                      game_events_test::RegState* out, void* adapter);

extern uint8_t g_test_helper_ret;
extern uint32_t g_test_helper_calls;
extern uint32_t g_test_helper_ecx;
extern uint32_t g_test_helper_edx;
__attribute__((ms_abi)) uint8_t test_release_helper_fn(uint32_t ecx, uint32_t edx);
extern void test_release_resume();
extern void test_release_after_call();
__attribute__((sysv_abi)) void test_run_release_subpages(const game_events_test::RegState* in,
                                                         game_events_test::RegState* out, void* adapter);

extern void test_jmp_site_resume();
__attribute__((sysv_abi)) void test_run_jmp_site(const game_events_test::RegState* in, game_events_test::RegState* out,
                                                 void* adapter);

extern void test_block_resume();
__attribute__((sysv_abi)) uint32_t test_mip_block(uint64_t va, uint32_t bytes, void* adapter);
extern void test_mip_resume();
__attribute__((sysv_abi)) void test_run_mip_residency(const game_events_test::RegState* in,
                                                      game_events_test::RegState* out, void* adapter);

extern uint64_t g_test_pool_free_va;
extern uint64_t g_test_pool_free_bytes;
extern void test_pool_free_resume();
extern void test_pool_free_after_call();
__attribute__((sysv_abi)) void test_run_pool_free(const game_events_test::RegState* in, game_events_test::RegState* out,
                                                  void* adapter);

extern void test_place_resource_resume();
__attribute__((sysv_abi)) void test_run_place_resource(const game_events_test::RegState* in,
                                                       game_events_test::RegState* out, void* adapter);

extern uint64_t g_test_wb_lines;
extern uint64_t g_test_wb_first_rcx;
extern uint64_t g_test_wb_rax;
extern void test_writeback_resume();
extern void test_writeback_after_call();
__attribute__((sysv_abi)) void test_run_explicit_writeback(const game_events_test::RegState* in,
                                                           game_events_test::RegState* out, void* adapter);

extern game_events_test::RangeESuffixSlots* g_test_suffix_slots;
extern void test_range_e_suffix_redirect_resume();
__attribute__((sysv_abi)) void test_run_range_e_suffix_redirect(const game_events_test::RegState* in,
                                                                game_events_test::RegState* out, void* adapter,
                                                                game_events_test::RangeESuffixSlots* slots);
}
